//! Makes, changes and removes groups and arrays.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use bolide_base::changing::Changing;
use bolide_base::{Error, Result};
use bolide_far::Store;
use serde_json::{Value, json};

use crate::chunk::places;
use crate::create::{Files as Descriptions, New};
use crate::error::{argument, damaged, unsupported};
use crate::far::Files;
use crate::group::{find_array, json};
use crate::write::{Along, hold, publish, remove};
use crate::{Array, Group, Ice, Map, Node, ice, loose};

/// The files that make a folder a group or an array.
const SIGNS: [&str; 3] = ["zarr.json", ".zarray", ".zgroup"];
/// What else says something about one.
const OTHERS: [&str; 2] = [".zattrs", ".zmetadata"];

/// The store that has a file, if it is not on a disk.
type Far<'a> = Option<&'a Arc<Files>>;

impl Group {
    /// Make a new group on a disk, in version 2 or 3 of Zarr. What Zarr has at this path is an error, unless it may be
    /// `replaced`, with everything in it. Arrays and groups that are in a folder without a description stay as they are.
    pub fn create(path: impl AsRef<Path>, version: u8, attributes: &Map, replaces: bool) -> Result<Group> {
        create(path.as_ref(), group(version, attributes)?, replaces, None)?;
        Group::open(path.as_ref())
    }

    /// The same on a server, with what [`Group::open_from`] takes.
    pub fn create_from(
        store: Arc<dyn Store>,
        name: impl Into<PathBuf>,
        version: u8,
        attributes: &Map,
        replaces: bool,
    ) -> Result<Group> {
        let far = Files::open(store, name)?;
        create(far.name(), group(version, attributes)?, replaces, Some(&far))?;
        Group::expect(far.name(), Some(&far))
    }

    /// Make a new group in this one, in the same version. If the name has several parts, those in front of the last one
    /// become groups as well, unless they are there.
    pub fn create_group(&self, name: &str, attributes: &Map, replaces: bool) -> Result<Group> {
        let path = self.inside(name)?;
        self.make_way(name)?;
        create(&path, group(self.version(), attributes)?, replaces, self.far.as_ref())?;
        self.group(name)
    }

    /// The same for an array.
    pub fn create_array(&self, name: &str, about: &New, replaces: bool) -> Result<Array> {
        let path = self.inside(name)?;
        let files = array(&path, about, self.version())?;
        self.make_way(name)?;
        create(&path, files, replaces, self.far.as_ref())?;
        self.array(name)
    }

    /// Make groups of all folders on the way to this name.
    fn make_way(&self, name: &str) -> Result<()> {
        for (end, _) in name.match_indices('/') {
            let folder = &name[..end];
            if self.has_array(folder) {
                return Err(argument!("{}: {folder} is an array, and has room for nothing", self.path().display()));
            }
            if !self.has_group(folder) {
                let files = group(self.version(), &Map::new())?;
                create(&self.inside(folder)?, files, false, self.far.as_ref())?;
            }
        }
        Ok(())
    }

    /// Remove a group or an array in this one, with everything in it.
    pub fn remove(&self, name: &str) -> Result<()> {
        let (path, far) = (self.inside(name)?, self.far.as_ref());
        if !is_node(&path, far)? {
            return Err(Error::Missing(format!("{}: there is no group or array of Zarr", path.display())));
        }
        remove_all(&path, far)
    }

    /// The same group with these attributes in place of the ones that it had.
    pub fn with_attributes(&self, attributes: &Map) -> Result<Group> {
        let far = self.far.as_ref();
        set_attributes(self.path(), self.version(), attributes, far)?;
        Group::expect(self.path(), far)
    }

    /// Put the descriptions of everything in this group into its own, so that a server gets one question for all of them.
    /// Whoever changes a description later has to do this again.
    pub fn consolidate(&self) -> Result<()> {
        let (mut all, far) = (Map::new(), self.far.as_ref());
        if let Some(far) = far {
            // What somebody has put into one place before is of no use here.
            far.forget();
        }
        self.collect("", &mut all)?;
        if self.version() == 2 {
            for name in [".zgroup", ".zattrs"] {
                if let Some(about) = json(&self.path().join(name), far)? {
                    all.insert(name.into(), about);
                }
            }
            let about = json!({"zarr_consolidated_format": 1, "metadata": all});
            return write(&self.path().join(".zmetadata"), &about, true, far).map(drop);
        }
        let mut edit = Edit::begin(self.path(), "zarr.json", far)?;
        let all = json!({"kind": "inline", "must_understand": false, "metadata": all});
        edit.about.insert("consolidated_metadata".into(), all);
        edit.write(far)
    }

    /// The descriptions of everything in this group, whose own path is `place`.
    fn collect(&self, place: &str, all: &mut Map) -> Result<()> {
        let far = self.far.as_ref();
        for name in self.names()? {
            let Some(node) = self.find_node(&name)? else { continue };
            let (path, place) = match &node {
                Node::Group(group) => (group.path(), format!("{place}{name}")),
                Node::Array(array) => (array.path(), format!("{place}{name}")),
            };
            if let Some(mut about) = json(&path.join("zarr.json"), far)? {
                if let Value::Object(about) = &mut about {
                    about.remove("consolidated_metadata");
                }
                all.insert(place.clone(), about);
            } else {
                for file in [".zgroup", ".zarray", ".zattrs"] {
                    if let Some(about) = json(&path.join(file), far)? {
                        all.insert(format!("{place}/{file}"), about);
                    }
                }
            }
            if let Node::Group(group) = node {
                group.collect(&format!("{place}/"), all)?;
            }
        }
        Ok(())
    }
}

impl Array {
    /// Make a new array on a disk that is in no group.
    pub fn create(path: impl AsRef<Path>, version: u8, about: &New, replaces: bool) -> Result<Array> {
        let path = path.as_ref();
        create(path, array(path, about, version)?, replaces, None)?;
        Array::expect(path, None)
    }

    /// The same on a server.
    pub fn create_from(
        store: Arc<dyn Store>,
        name: impl Into<PathBuf>,
        version: u8,
        about: &New,
        replaces: bool,
    ) -> Result<Array> {
        let far = Files::open(store, name)?;
        create(far.name(), array(far.name(), about, version)?, replaces, Some(&far))?;
        Array::expect(far.name(), Some(&far))
    }

    fn expect(path: &Path, far: Far) -> Result<Array> {
        let array = find_array(path, far, &mut Default::default())?;
        array.ok_or_else(|| Error::Missing(format!("{}: this is no array of Zarr", path.display())))
    }

    /// The same array with these attributes in place of the ones that it had.
    pub fn with_attributes(&self, attributes: &Map) -> Result<Array> {
        let (version, far) = (if self.is_version_2 { 2 } else { 3 }, self.far.as_ref());
        set_attributes(self.path(), version, attributes, far)?;
        Array::expect(self.path(), far)
    }

    /// The same array with another shape. Values that are not inside of that any more are gone, also if it becomes longer
    /// again.
    pub fn resized(&self, shape: &[usize], threads: usize) -> Result<Array> {
        self.change_shape(|_| Ok(shape.to_vec()), |_, _| Ok(()), threads)
    }

    /// The same array with more values at the end of an axis, which `write` puts there: it gets the longer array, and the
    /// first new place. Nobody sees the array longer before that is done. If others append to it at the same time, also from
    /// other processes, one comes after the other. A server has nothing for that, so there only one may append.
    pub fn appended(
        &self,
        axis: usize,
        count: usize,
        write: impl FnOnce(&Array, &[Along]) -> Result<()>,
    ) -> Result<Array> {
        if axis >= self.shape.len() {
            return Err(argument!("{}: there is no axis {axis}", self.path().display()));
        }
        let longer = |shape: &[usize]| {
            let mut longer = shape.to_vec();
            let end = longer[axis].checked_add(count);
            longer[axis] = end.ok_or_else(|| argument!("no axis is as long as this"))?;
            Ok(longer)
        };
        let write = |longer: &Array, old: &[usize]| {
            let places = longer.shape.iter().zip(old).map(|(&length, &old)| match old == length {
                true => Along::all(length),
                false => Along::Span(crate::Span { start: old, count: length - old, step: 1 }),
            });
            match count {
                0 => Ok(()),
                _ => write(longer, &places.collect::<Vec<_>>()),
            }
        };
        self.change_shape(longer, write, 1)
    }

    /// Give it the shape that `shape` makes of the one in the file, after `write` has put there what is new.
    fn change_shape(
        &self,
        shape: impl FnOnce(&[usize]) -> Result<Vec<usize>>,
        write: impl FnOnce(&Array, &[usize]) -> Result<()>,
        threads: usize,
    ) -> Result<Array> {
        let (path, far) = (self.path(), self.far.as_ref());
        if self.stored != self.form.size().unwrap_or(1) {
            return Err(unsupported!("{}: a field of records changes together with the others", path.display()));
        }
        let name = if self.is_version_2 { ".zarray" } else { "zarr.json" };
        let mut edit = Edit::begin(path, name, far)?;
        let old = Array::expect(path, far)?;
        let shape = shape(&old.shape)?;
        if shape.len() != old.shape.len() {
            return Err(argument!("{}: {shape:?} is no shape for {} axes", path.display(), old.shape.len()));
        }
        edit.about.insert("shape".into(), json!(shape));
        let new = old.with_shape(&shape)?;
        if let Some(uneven) = &new.uneven {
            edit.about.insert("chunk_grid".into(), uneven.describe());
        }
        let grows_first = far.is_some_and(|far| far.grows_first().load(Relaxed));
        if grows_first {
            edit.write(far)?;
        }
        write(&new, &old.shape)?;
        if !grows_first {
            edit.write(far)?;
        }
        if shape.iter().zip(&old.shape).any(|(new, old)| new < old) {
            old.remove_outside(&new)?;
            new.trim(threads)?;
        }
        Array::expect(path, far)
    }

    /// Remove all files that the same array with another shape does not have.
    fn remove_outside(&self, new: &Array) -> Result<()> {
        let staying = new.count_files();
        let outside = places(self.count_files()).filter(|place| place.iter().zip(&staying).any(|(i, n)| i >= n));
        let mut paths = outside.map(|place| self.path_named(&place));
        match &self.far {
            Some(far) => far.delete(paths),
            None => paths.try_for_each(|path| remove(&path).map(drop)),
        }
    }

    /// How many files with chunks it has along each axis.
    fn count_files(&self) -> Vec<usize> {
        let count = || self.shape.iter().zip(&*self.files()).map(|(length, file)| length.div_ceil(*file)).collect();
        self.uneven.as_ref().map_or_else(count, |uneven| uneven.counts())
    }
}

/// The files that describe a new group.
fn group(version: u8, attributes: &Map) -> Result<Descriptions> {
    let files = match version {
        2 => vec![(".zattrs", attributes.clone().into()), (".zgroup", json!({"zarr_format": 2}))],
        3 => vec![("zarr.json", json!({"zarr_format": 3, "node_type": "group", "attributes": attributes}))],
        _ => return Err(argument!("this version does not write version {version} of Zarr")),
    };
    Ok(files.into_iter().filter(|(name, _)| *name != ".zattrs" || !attributes.is_empty()).collect())
}

/// The files that describe a new array, if it is one that this version can read and write.
fn array(path: &Path, about: &New, version: u8) -> Result<Descriptions> {
    let files = about.describe(version)?;
    if let Some((_, about)) = files.last() {
        let array = match version {
            2 => Array::version_2(path, about, Map::new()),
            _ => Array::version_3(path, about),
        };
        array?.codecs.check_writable()?;
    }
    Ok(files)
}

fn is_node(path: &Path, far: Far) -> Result<bool> {
    let Some(far) = far else { return Ok(SIGNS.iter().any(|name| path.join(name).is_file())) };
    far.look_again(path)?;
    Ok(far.has(path))
}

/// Write the files of a new group or array.
fn create(path: &Path, files: Descriptions, replaces: bool, far: Far) -> Result<()> {
    if far.is_none() && path.is_file() {
        return Err(unsupported!("{}: this is a file, and this version makes folders", path.display()));
    }
    if far.is_none() && Ice::is_at(path) {
        return Err(ice::read_only().at(path.display()));
    }
    let is_there = is_node(path, far)?;
    if is_there && !replaces {
        return Err(argument!("{}: there is a group or an array of Zarr already", path.display()));
    }
    if is_there {
        remove_all(path, far)?;
    }
    let is_array = files.iter().any(|(_, about)| about.get("shape").is_some());
    if far.is_none() && is_array && fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_some()) {
        return Err(argument!("{}: this folder has something else in it", path.display()));
    }
    for (name, about) in files {
        let file = path.join(name);
        if !write(&file, &about, false, far)? {
            return Err(argument!("{}: somebody else has just made this file", file.display()));
        }
    }
    Ok(())
}

/// First what makes it something of Zarr, so that nobody finds a half of it.
fn remove_all(path: &Path, far: Far) -> Result<()> {
    let Some(far) = far else {
        SIGNS.iter().try_for_each(|name| remove(&path.join(name)).map(drop))?;
        return fs::remove_dir_all(path).map_err(|error| Error::io(path, &error));
    };
    // What somebody has put into one place before can lack something.
    far.forget();
    remove_from(path, far)
}

/// Remove what Zarr has there. Nobody says what else is in a folder on a server.
fn remove_from(path: &Path, far: &Arc<Files>) -> Result<()> {
    let node = Node::find(path, Some(far))?;
    let names = if let Some(Node::Group(group)) = &node { group.names()? } else { Vec::new() };
    far.delete(SIGNS.iter().chain(&OTHERS).map(|name| path.join(name)))?;
    if let Some(Node::Array(array)) = &node {
        far.delete(places(array.count_files()).map(|place| array.path_named(&place)))?;
    }
    names.iter().try_for_each(|name| remove_from(&path.join(name), far))
}

fn set_attributes(path: &Path, version: u8, attributes: &Map, far: Far) -> Result<()> {
    if version == 2 {
        return write(&path.join(".zattrs"), attributes, true, far).map(drop);
    }
    let mut edit = Edit::begin(path, "zarr.json", far)?;
    edit.about.insert("attributes".into(), attributes.clone().into());
    edit.write(far)
}

/// A description that somebody changes, with all that nobody here knows of. On a disk, nobody else can do so before this
/// is dropped.
struct Edit {
    file: PathBuf,
    about: Map,
    _held: Option<Changing>,
}

impl Edit {
    fn begin(path: &Path, name: &str, far: Far) -> Result<Edit> {
        let file = path.join(name);
        let _held = match far {
            Some(far) => {
                far.look_again(path)?;
                None
            }
            None => hold(&file)?,
        };
        match json(&file, far)? {
            Some(Value::Object(about)) => Ok(Edit { file, about, _held }),
            Some(_) => Err(damaged!("{}: this describes nothing", file.display())),
            None => Err(Error::Missing(format!("{}: it is gone", file.display()))),
        }
    }

    fn write(&self, far: Far) -> Result<()> {
        write(&self.file, &self.about, true, far).map(drop)
    }
}

/// Write a description. On a disk, this is false if it is there already and may not be replaced.
fn write(path: &Path, about: &impl serde::Serialize, replaces: bool, far: Far) -> Result<bool> {
    let text = loose::python(serde_json::to_string_pretty(about).unwrap_or_default()).into_bytes();
    match far {
        Some(far) => far.describe(path, text).map(|()| true),
        None => publish(path, &text, replaces),
    }
}
