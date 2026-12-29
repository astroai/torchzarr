//! Groups: folders of arrays and other groups, with attributes.

use std::collections::{BTreeMap, HashMap};
use std::fs::DirEntry;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::slow::{Timed, is_slow};
use bolide_base::steady::steady;
use bolide_base::{Error, File, Result, Source, Version};
use bolide_far::{Asked, Store};
use bolide_gather::Disk;
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::{damaged, unsupported};
use crate::far::Files;
use crate::{Array, Map};

/// The largest file with a description. Real ones have some kilobytes.
pub const LONGEST: u64 = 1 << 26;

/// What a path leads to.
#[derive(Clone, Debug)]
pub enum Node {
    Group(Group),
    Array(Box<Array>),
}

impl Node {
    pub fn open(path: impl Into<PathBuf>) -> Result<Node> {
        Node::expect(&path.into(), None)
    }

    /// Open something that is not on a disk of this machine.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Node> {
        let far = Files::open(store, name)?;
        Node::expect(far.name(), Some(&far))
    }

    fn find(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Node>> {
        match Group::find(path, far)? {
            Some(group) => Ok(Some(Node::Group(group))),
            None => Ok(find_array(path, far)?.map(Node::of)),
        }
    }

    fn of(array: Array) -> Node {
        Node::Array(Box::new(array))
    }

    fn expect(path: &Path, far: Option<&Arc<Files>>) -> Result<Node> {
        let node = Node::find(path, far)?;
        node.ok_or_else(|| Error::Missing(format!("{}: there is no group or array of Zarr", path.display())))
    }
}

/// A folder of arrays and other groups.
#[derive(Clone, Debug)]
pub struct Group {
    path: PathBuf,
    attributes: Map,
    /// The store that has it, if it is not on a disk.
    far: Option<Arc<Files>>,
    /// The arrays that somebody has opened, in this group and in those that come from it.
    arrays: Arc<Arrays>,
}

/// Arrays that stay open, with the tables of their shards and the chunks that stay in memory. So whoever asks for an
/// array by its name for each batch loses none of that.
#[derive(Default)]
struct Arrays(Lock<HashMap<PathBuf, Known>>);

struct Known {
    array: Array,
    /// The versions of the files that describe it, if they are on a disk.
    versions: Versions,
}

type Versions = [Option<Version>; 3];

/// Those of an array, in the order in which they count.
const OF_ARRAYS: [&str; 3] = ["zarr.json", ".zarray", ".zattrs"];
/// So many arrays stay open at most.
const MOST_OPEN: usize = 4096;

impl std::fmt::Debug for Arrays {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} arrays", self.0.lock().len())
    }
}

impl Arrays {
    /// The array at a path, if somebody has opened it and its description is still the same.
    fn get(&self, path: &Path) -> Option<Array> {
        let (array, versions) = {
            let known = self.0.lock();
            let known = known.get(path)?;
            (known.array.clone(), known.versions)
        };
        // What is open on a server does not change.
        let is_same = array.is_far() || versions == OF_ARRAYS.map(|name| Version::at(&path.join(name)).ok());
        is_same.then_some(array)
    }

    /// Open an array, if there is one.
    fn open(&self, path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Array>> {
        // These come first. If somebody writes a description between that and reading it, the next one opens it again.
        let versions = match far {
            Some(_) => Some([None; 3]),
            None => versions_of(path),
        };
        let array = find_array(path, far)?;
        if let (Some(array), Some(versions)) = (&array, versions) {
            let mut known = self.0.lock();
            if known.len() >= MOST_OPEN {
                known.clear();
            }
            known.insert(path.to_owned(), Known { array: array.clone(), versions });
        }
        Ok(array)
    }
}

/// The versions of the files that describe an array, unless one is so young that another change could go unnoticed.
fn versions_of(path: &Path) -> Option<Versions> {
    let mut versions = [None; 3];
    for (version, name) in versions.iter_mut().zip(OF_ARRAYS) {
        match File::open(path.join(name)) {
            Ok(file) if file.is_settled() => *version = Some(file.opened()),
            Err(Error::Missing(_)) => (),
            _ => return None,
        }
    }
    Some(versions)
}

impl Group {
    pub fn open(path: impl Into<PathBuf>) -> Result<Group> {
        Group::expect(&path.into(), None)
    }

    /// Open a group that is not on a disk of this machine.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Group> {
        let far = Files::open(store, name)?;
        Group::expect(far.name(), Some(&far))
    }

    /// The same, or nothing if the store has something else.
    pub fn find_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Option<Group>> {
        let far = Files::open(store, name)?;
        Group::find(far.name(), Some(&far))
    }

    fn expect(path: &Path, far: Option<&Arc<Files>>) -> Result<Group> {
        let group = Group::find(path, far)?;
        group.ok_or_else(|| Error::Missing(format!("{}: this is no group of Zarr", path.display())))
    }

    /// The group at a path, if there is one.
    fn find(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Group>> {
        let read = |name| read(&path.join(name), far);
        let attributes = match read("zarr.json")? {
            Some(bytes) => {
                // The description can hold those of everything in the group once more. They are not even looked at.
                let explain = |error| damaged!("{}: {error}", path.display());
                let fields: BTreeMap<String, &RawValue> = serde_json::from_slice(&bytes).map_err(explain)?;
                let field = |name| fields.get(name).map(|text| serde_json::from_str::<Value>(text.get()));
                check_version(path, field("zarr_format").transpose().map_err(explain)?.as_ref())?;
                if field("node_type").transpose().map_err(explain)? != Some("group".into()) {
                    return Ok(None);
                }
                field("attributes").transpose().map_err(explain)?
            }
            None if is_there(&path.join(".zgroup"), far)? => json(&path.join(".zattrs"), far)?,
            None => return Ok(None),
        };
        Ok(Some(Group {
            path: path.to_owned(),
            attributes: map(attributes),
            far: far.cloned(),
            arrays: Arc::default(),
        }))
    }

    /// Whether there is a group in this folder.
    pub fn is_at(path: &Path) -> bool {
        path.join(".zgroup").is_file() || path.join("zarr.json").is_file()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn attributes(&self) -> &Map {
        &self.attributes
    }

    /// Whether a server has it, and not a disk.
    pub fn is_far(&self) -> bool {
        self.far.is_some()
    }

    pub fn has(&self, name: &str) -> bool {
        self.inside(name).is_ok_and(|path| match &self.far {
            Some(far) => far.has(&path),
            None => path.is_dir(),
        })
    }

    pub fn has_group(&self, name: &str) -> bool {
        self.find_group(name).is_ok_and(|group| group.is_some())
    }

    /// Whether there is the description of an array. Nobody looks what it says.
    pub fn has_array(&self, name: &str) -> bool {
        let far = self.far.as_ref();
        let is_here = |path: PathBuf, file| is_there(&path.join(file), far).unwrap_or(false);
        self.inside(name).is_ok_and(|path| {
            is_here(path.clone(), ".zarray") || is_here(path.clone(), "zarr.json") && !self.has_group(name)
        })
    }

    /// A group in this one, or nothing if there is something else by this name.
    pub fn find_group(&self, name: &str) -> Result<Option<Group>> {
        let group = Group::find(&self.inside(name)?, self.far.as_ref())?;
        Ok(group.map(|group| self.with_arrays(group)))
    }

    pub fn group(&self, name: &str) -> Result<Group> {
        Group::expect(&self.inside(name)?, self.far.as_ref()).map(|group| self.with_arrays(group))
    }

    fn with_arrays(&self, group: Group) -> Group {
        Group { arrays: self.arrays.clone(), ..group }
    }

    pub fn array(&self, name: &str) -> Result<Array> {
        let path = self.inside(name)?;
        if let Some(array) = self.arrays.get(&path) {
            return Ok(array);
        }
        let array = self.arrays.open(&path, self.far.as_ref())?;
        array.ok_or_else(|| Error::Missing(format!("{}: this is no array of Zarr", path.display())))
    }

    /// A group or an array in this one, or nothing if there is neither.
    pub fn find_node(&self, name: &str) -> Result<Option<Node>> {
        let (path, far) = (self.inside(name)?, self.far.as_ref());
        if let Some(array) = self.arrays.get(&path) {
            return Ok(Some(Node::of(array)));
        }
        match Group::find(&path, far)? {
            Some(group) => Ok(Some(Node::Group(self.with_arrays(group)))),
            None => Ok(self.arrays.open(&path, far)?.map(Node::of)),
        }
    }

    /// Ask for the description of something in this group: the server, or the system if reads are slow at the moment. What
    /// comes from a server is only there for as long as somebody has the answer.
    pub fn ask(&self, name: &str) -> Vec<Asked> {
        if let (Some(far), Ok(path)) = (&self.far, self.inside(name)) {
            return far.ask_about_all(&path);
        }
        let (true, Ok(path)) = (is_slow(), self.inside(name)) else {
            return Vec::new();
        };
        for names in [&["zarr.json"][..], &[".zarray", ".zattrs", ".zgroup"]] {
            let files = names.iter().filter_map(|name| File::open(path.join(name)).map(Timed).ok());
            if files.map(|file| file.prepare(0..file.size().min(LONGEST))).count() > 0 {
                break;
            }
        }
        Vec::new()
    }

    /// The names of all folders in this one, in the order of the alphabet.
    pub fn names(&self) -> Result<Vec<String>> {
        if let Some(far) = &self.far {
            let mut names = far.folders(&self.path)?;
            names.sort();
            return Ok(names);
        }
        let entries = std::fs::read_dir(&self.path).map_err(|error| Error::io(&self.path, &error))?;
        // Another question about each entry is only needed for links.
        let is_folder = |entry: &DirEntry| match entry.file_type() {
            Ok(kind) if !kind.is_symlink() => kind.is_dir(),
            _ => entry.path().is_dir(),
        };
        let folders = entries.flatten().filter(is_folder);
        let mut names: Vec<_> = folders.filter_map(|entry| entry.file_name().into_string().ok()).collect();
        names.sort();
        Ok(names)
    }

    /// The path of something in this group. A name in a file could lead out of it.
    fn inside(&self, name: &str) -> Result<PathBuf> {
        let is_inside = Path::new(name).components().all(|part| matches!(part, Component::Normal(_)));
        if name.is_empty() || !is_inside {
            return Err(damaged!("{}: {name:?} is not in this group", self.path.display()));
        }
        Ok(self.path.join(name))
    }
}

/// The array at a path, if there is one.
fn find_array(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Array>> {
    let json = |name| json(&path.join(name), far);
    let open = || match json("zarr.json")? {
        Some(about) => {
            check_version(path, about.get("zarr_format"))?;
            Array::version_3(path, &about).map(Some)
        }
        None => match json(".zarray")? {
            Some(about) => Array::version_2(path, &about, map(json(".zattrs")?)).map(Some),
            None => Ok(None),
        },
    };
    let array = open().map_err(|error| error.at(path.display()))?;
    Ok(array.map(|array| array.in_store(far)))
}

fn check_version(path: &Path, version: Option<&Value>) -> Result<()> {
    match version.and_then(Value::as_u64) {
        Some(3) => Ok(()),
        version => Err(unsupported!("{}: the version of Zarr is {version:?}", path.display())),
    }
}

/// A description, if there is such a file.
fn json(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Value>> {
    let value = read(path, far)?.map(|bytes| serde_json::from_slice(&bytes));
    value.transpose().map_err(|error| damaged!("{}: {error}", path.display()))
}

fn is_there(path: &Path, far: Option<&Arc<Files>>) -> Result<bool> {
    match far {
        Some(far) => Ok(far.description(path)?.is_some()),
        None => Ok(path.is_file()),
    }
}

fn read(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Vec<u8>>> {
    if let Some(far) = far {
        return far.description(path);
    }
    steady(|| {
        let file = match Disk::open(path) {
            Ok(file) => file,
            Err(Error::Missing(_)) => return Ok(None),
            Err(error) => return Err(error),
        };
        if file.size() > LONGEST {
            return Err(damaged!("{}: this file is too long", path.display()));
        }
        let bytes = file.read_range(0..file.size());
        // It may be longer by now.
        file.file().check()?;
        bytes.map(Some)
    })
}

fn map(value: Option<Value>) -> Map {
    match value {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}
