//! Makes, changes and removes groups and arrays.

use std::fs;
use std::path::Path;

use bolide_base::{Error, Result};
use serde_json::{Value, json};

use crate::chunk::places;
use crate::create::{Files, New};
use crate::error::{argument, damaged, unsupported};
use crate::group::{find_array, json};
use crate::write::{Along, hold, publish, remove};
use crate::{Array, Group, Map, Node};

/// The files that make a folder a group or an array.
const SIGNS: [&str; 3] = ["zarr.json", ".zarray", ".zgroup"];

impl Group {
    /// Make a new group on a disk, in version 2 or 3 of Zarr. What Zarr has at this path is an error, unless it may be
    /// `replaced`, with everything in it. Arrays and groups that are in a folder without a description stay as they are.
    pub fn create(path: impl AsRef<Path>, version: u8, attributes: &Map, replaces: bool) -> Result<Group> {
        let files = match version {
            2 => vec![(".zattrs", attributes.clone().into()), (".zgroup", json!({"zarr_format": 2}))],
            3 => vec![("zarr.json", json!({"zarr_format": 3, "node_type": "group", "attributes": attributes}))],
            _ => return Err(argument!("this version does not write version {version} of Zarr")),
        };
        let files = files.into_iter().filter(|(name, _)| *name != ".zattrs" || !attributes.is_empty());
        create(path.as_ref(), files.collect(), replaces)?;
        Group::open(path.as_ref())
    }

    /// Make a new group in this one, in the same version. If the name has several parts, those in front of the last one
    /// become groups as well, unless they are there.
    pub fn create_group(&self, name: &str, attributes: &Map, replaces: bool) -> Result<Group> {
        let path = self.inside(name)?;
        self.make_way(name)?;
        Group::create(path, self.version(), attributes, replaces)?;
        self.group(name)
    }

    /// The same for an array.
    pub fn create_array(&self, name: &str, about: &New, replaces: bool) -> Result<Array> {
        let (path, version) = (self.inside(name)?, self.version());
        let files = files_of(&path, about, version)?;
        self.make_way(name)?;
        create(&path, files, replaces)?;
        self.array(name)
    }

    /// Make groups of all folders on the way to this name.
    fn make_way(&self, name: &str) -> Result<()> {
        if self.is_far() {
            return Err(unsupported!("{}: this version does not write to servers", self.path().display()));
        }
        for (end, _) in name.match_indices('/') {
            let folder = &name[..end];
            if self.has_array(folder) {
                return Err(argument!("{}: {folder} is an array, and has room for nothing", self.path().display()));
            }
            if !self.has_group(folder) {
                Group::create(self.inside(folder)?, self.version(), &Map::new(), false)?;
            }
        }
        Ok(())
    }

    /// Remove a group or an array in this one from the disk, with everything in it.
    pub fn remove(&self, name: &str) -> Result<()> {
        if self.is_far() {
            return Err(unsupported!("{}: this version does not write to servers", self.path().display()));
        }
        let path = self.inside(name)?;
        if !is_node(&path) {
            return Err(Error::Missing(format!("{}: there is no group or array of Zarr", path.display())));
        }
        remove_all(&path)
    }

    /// The same group with these attributes in place of the ones that it had.
    pub fn with_attributes(&self, attributes: &Map) -> Result<Group> {
        set_attributes(self.path(), self.is_far(), self.version(), attributes)?;
        Group::open(self.path())
    }

    /// Put the descriptions of everything in this group into its own, so that a server gets one question for all of them.
    /// Whoever changes a description later has to do this again.
    pub fn consolidate(&self) -> Result<()> {
        let mut all = Map::new();
        self.collect("", &mut all)?;
        if self.version() == 2 {
            for name in [".zgroup", ".zattrs"] {
                if let Some(about) = json(&self.path().join(name), None)? {
                    all.insert(name.into(), about);
                }
            }
            let about = json!({"zarr_consolidated_format": 1, "metadata": all});
            return publish(&self.path().join(".zmetadata"), &text(&about), true).map(drop);
        }
        edit(&self.path().join("zarr.json"), |about| {
            let all = json!({"kind": "inline", "must_understand": false, "metadata": all});
            about.insert("consolidated_metadata".into(), all);
            Ok(())
        })
    }

    /// The descriptions of everything in this group, whose own path is `place`.
    fn collect(&self, place: &str, all: &mut Map) -> Result<()> {
        for name in self.names()? {
            let Some(node) = self.find_node(&name)? else { continue };
            let (path, place) = match &node {
                Node::Group(group) => (group.path(), format!("{place}{name}")),
                Node::Array(array) => (array.path(), format!("{place}{name}")),
            };
            if let Some(mut about) = json(&path.join("zarr.json"), None)? {
                if let Value::Object(about) = &mut about {
                    about.remove("consolidated_metadata");
                }
                all.insert(place.clone(), about);
            } else {
                for file in [".zgroup", ".zarray", ".zattrs"] {
                    if let Some(about) = json(&path.join(file), None)? {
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
        create(path.as_ref(), files_of(path.as_ref(), about, version)?, replaces)?;
        Array::open(path.as_ref())
    }

    /// The array at this path on a disk.
    pub fn open(path: &Path) -> Result<Array> {
        let array = find_array(path, None, &mut Default::default())?;
        array.ok_or_else(|| Error::Missing(format!("{}: this is no array of Zarr", path.display())))
    }

    /// The same array with these attributes in place of the ones that it had.
    pub fn with_attributes(&self, attributes: &Map) -> Result<Array> {
        let version = if self.is_version_2 { 2 } else { 3 };
        set_attributes(self.path(), self.is_far(), version, attributes)?;
        Array::open(self.path())
    }

    /// The same array with another shape. Values that are not inside of that any more are gone, also if it becomes longer
    /// again.
    pub fn resized(&self, shape: &[usize], threads: usize) -> Result<Array> {
        self.change_shape(|_| Ok(shape.to_vec()), |_, _| Ok(()), threads)
    }

    /// The same array with more values at the end of an axis, which `write` puts there: it gets the longer array, and the
    /// first new place. Nobody sees the array longer before that is done. If others append to it at the same time, also from
    /// other processes, one comes after the other.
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
        if self.is_far() || self.stored != self.form.size().unwrap_or(1) {
            let why = "this version does not write to servers, or only a field of records";
            return Err(unsupported!("{}: {why}", self.path().display()));
        }
        let path = self.path();
        let file = path.join(if self.is_version_2 { ".zarray" } else { "zarr.json" });
        // Nobody else may change it before this is done.
        let held = hold(&file)?;
        let mut about = json(&file, None)?.filter(|_| held.is_some());
        let about = about.as_mut().and_then(Value::as_object_mut);
        let about = about.ok_or_else(|| Error::Missing(format!("{}: the array is gone", path.display())))?;
        let old = Array::open(path)?;
        let shape = shape(&old.shape)?;
        if shape.len() != old.shape.len() {
            return Err(argument!("{}: {shape:?} is no shape for {} axes", path.display(), old.shape.len()));
        }
        about.insert("shape".into(), json!(shape));
        let new = old.with_shape(&shape)?;
        write(&new, &old.shape)?;
        // The whole one that has those of all others in it is not right any more.
        publish(&file, &text(about), true)?;
        let is_shorter = |(new, old): (&usize, &usize)| new < old;
        if shape.iter().zip(&old.shape).any(is_shorter) {
            old.remove_outside(&shape)?;
            new.trim(threads)?;
        }
        Array::open(path)
    }

    /// Remove all files that have nothing which is inside of this shape.
    fn remove_outside(&self, shape: &[usize]) -> Result<()> {
        let files = self.shards().unwrap_or_else(|| self.chunks.clone());
        let grid = |shape: &[usize]| -> Vec<usize> {
            shape.iter().zip(&files).map(|(length, file)| length.div_ceil(*file)).collect()
        };
        let staying = grid(shape);
        for place in places(grid(&self.shape)) {
            if place.iter().zip(&staying).any(|(place, count)| place >= count) {
                remove(&self.path_named(&place))?;
            }
        }
        Ok(())
    }
}

fn is_node(path: &Path) -> bool {
    SIGNS.iter().any(|name| path.join(name).is_file())
}

/// The files that describe a new array, if it is one that this version can read and write.
fn files_of(path: &Path, about: &New, version: u8) -> Result<Files> {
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

/// Write the files of a new group or array.
fn create(path: &Path, files: Files, replaces: bool) -> Result<()> {
    let is_there = is_node(path);
    if is_there && !replaces {
        return Err(argument!("{}: there is a group or an array of Zarr already", path.display()));
    }
    if is_there {
        remove_all(path)?;
    }
    let is_array = files.iter().any(|(_, about)| about.get("shape").is_some());
    if is_array && fs::read_dir(path).is_ok_and(|mut entries| entries.next().is_some()) {
        return Err(argument!("{}: this folder has something else in it", path.display()));
    }
    for (name, about) in files {
        let file = path.join(name);
        if !publish(&file, &text(&about), false)? {
            return Err(argument!("{}: somebody else has just made this file", file.display()));
        }
    }
    Ok(())
}

/// First what makes it something of Zarr, so that nobody finds a half of it.
fn remove_all(path: &Path) -> Result<()> {
    SIGNS.iter().try_for_each(|name| remove(&path.join(name)).map(drop))?;
    fs::remove_dir_all(path).map_err(|error| Error::io(path, &error))
}

fn set_attributes(path: &Path, is_far: bool, version: u8, attributes: &Map) -> Result<()> {
    if is_far {
        return Err(unsupported!("{}: this version does not write to servers", path.display()));
    }
    if version == 2 {
        return publish(&path.join(".zattrs"), &text(attributes), true).map(drop);
    }
    edit(&path.join("zarr.json"), |about| {
        about.insert("attributes".into(), attributes.clone().into());
        Ok(())
    })
}

/// Change a description, and leave alone what nobody here knows of.
fn edit(file: &Path, change: impl FnOnce(&mut Map) -> Result<()>) -> Result<()> {
    let _held = hold(file)?;
    let mut about = json(file, None)?.ok_or_else(|| Error::Missing(format!("{}: it is gone", file.display())))?;
    change(about.as_object_mut().ok_or_else(|| damaged!("{}: this describes nothing", file.display()))?)?;
    publish(file, &text(&about), true).map(drop)
}

fn text(about: &impl serde::Serialize) -> Vec<u8> {
    serde_json::to_vec_pretty(about).unwrap_or_default()
}
