//! Groups: folders of arrays and other groups, with attributes.

use std::collections::{BTreeMap, HashMap};
use std::fs::DirEntry;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use bolide_base::lock::Lock;
use bolide_base::slow::{Timed, is_slow};
use bolide_base::{Error, File, Result, Source, Version};
use bolide_far::{Asked, Store};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::error::{damaged, unsupported};
use crate::far::Files;
use crate::{Array, At, Ice, Map, Zip, disk, loose};

/// The largest file with a description. Real ones have some kilobytes.
pub const LONGEST: u64 = 1 << 26;

/// What a path leads to.
#[derive(Clone, Debug)]
pub enum Node {
    Group(Group),
    Array(Box<Array>),
}

impl Node {
    /// Open a folder, a zip file with one, or the newest version of a store of Icechunk.
    pub fn open(path: impl Into<PathBuf>) -> Result<Node> {
        open(&path.into(), Node::expect)
    }

    /// Open something that is not on a disk of this machine.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Node> {
        Node::of_files(&files_of(store, name.into())?)
    }

    pub(crate) fn of_files(far: &Arc<Files>) -> Result<Node> {
        Node::expect(far.name(), Some(far))
    }

    fn far(&self) -> Option<&Files> {
        match self {
            Node::Group(group) => group.far.as_deref(),
            Node::Array(array) => array.far.as_deref(),
        }
    }

    /// The name of the version that this is, if the store keeps the older ones too, as those of Icechunk do.
    pub fn snapshot(&self) -> Option<&str> {
        self.far()?.snapshot()
    }

    /// From now on, arrays from here that become longer say so before their new values are written. This is for stores
    /// that refuse a chunk behind the end of an array, and that nobody else sees before all is done.
    pub fn grow_first(&self) {
        if let Some(far) = self.far() {
            far.grows_first().store(true, Relaxed);
        }
    }

    pub(crate) fn find(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Node>> {
        match Group::find(path, far)? {
            Some(group) => Ok(Some(Node::Group(group))),
            None => Ok(find_array(path, far, &mut Seen::default())?.map(Node::of)),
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
    attributes: Arc<Map>,
    version: u8,
    /// The store that has it, if it is not on a disk.
    pub(crate) far: Option<Arc<Files>>,
    /// The arrays that somebody has opened, in this group and in those that come from it.
    arrays: Arc<Arrays>,
}

/// Arrays that stay open, with the tables of their shards and the chunks that stay in memory. So whoever asks for an
/// array by its name for each batch loses none of that.
#[derive(Default)]
struct Arrays(Lock<HashMap<PathBuf, Known>>);

struct Known {
    array: Array,
    /// That of the files on a server, if it is there.
    version: Option<Version>,
    /// The files that describe it, if they are on a disk.
    files: Vec<Described>,
}

/// The name of a file that describes something, and the version of it that somebody has read, or none if there was no
/// such file.
type Described = (&'static str, Option<Version>);

/// So many arrays stay open at most.
const MOST_OPEN: usize = 4096;

impl std::fmt::Debug for Arrays {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} arrays", self.0.lock().len())
    }
}

impl Arrays {
    /// The array at a path, if somebody has opened it and its description is still the same.
    fn get(&self, path: &Path, far: Option<&Arc<Files>>) -> Option<Array> {
        let (array, files) = {
            let known = self.0.lock();
            // On a server, only what this process has changed is another one.
            let known = known.get(path).filter(|known| known.version == far.map(|far| far.version()))?;
            (known.array.clone(), known.files.clone())
        };
        let is_same = files.iter().all(|(name, version)| *version == Version::at(&path.join(name)).ok());
        is_same.then_some(array)
    }

    /// Open an array, if there is one.
    fn open(&self, path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Array>> {
        let (mut seen, version) = (Seen::default(), far.map(|far| far.version()));
        let array = find_array(path, far, &mut seen)?;
        if let (Some(array), false) = (&array, seen.is_young) {
            let mut known = self.0.lock();
            if known.len() >= MOST_OPEN {
                known.clear();
            }
            known.insert(path.to_owned(), Known { array: array.clone(), version, files: seen.files });
        }
        Ok(array)
    }
}

/// The files that somebody has read to know what an array is.
#[derive(Default)]
pub struct Seen {
    files: Vec<Described>,
    /// Whether one is so young that another change of it could go unnoticed.
    is_young: bool,
}

impl Group {
    /// Open a folder, a zip file with one, or the newest version of a store of Icechunk.
    pub fn open(path: impl Into<PathBuf>) -> Result<Group> {
        open(&path.into(), Group::expect)
    }

    /// Open a group that is not on a disk of this machine.
    pub fn open_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Group> {
        let far = files_of(store, name.into())?;
        Group::expect(far.name(), Some(&far))
    }

    /// The same, or nothing if the store has something else.
    pub fn find_from(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Option<Group>> {
        let far = files_of(store, name.into())?;
        Group::find(far.name(), Some(&far))
    }

    pub(crate) fn expect(path: &Path, far: Option<&Arc<Files>>) -> Result<Group> {
        let group = Group::find(path, far)?;
        group.ok_or_else(|| Error::Missing(format!("{}: this is no group of Zarr", path.display())))
    }

    /// The group at a path, if there is one.
    fn find(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Group>> {
        let read = |name| read(&path.join(name), far);
        let mut version = 3;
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
            None if is_there(&path.join(".zgroup"), far)? => {
                version = 2;
                json(&path.join(".zattrs"), far)?
            }
            None => return Ok(None),
        };
        Ok(Some(Group {
            path: path.to_owned(),
            attributes: map(attributes).into(),
            version,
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

    /// The version of Zarr.
    pub fn version(&self) -> u8 {
        self.version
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

    /// Open an array. It has what is known about its files, and the chunks that stay in memory. So whoever reads from it
    /// more than once keeps it, and does not ask for it again.
    pub fn array(&self, name: &str) -> Result<Array> {
        let path = self.inside(name)?;
        let array = find_array(&path, self.far.as_ref(), &mut Seen::default())?;
        array.ok_or_else(|| Error::Missing(format!("{}: this is no array of Zarr", path.display())))
    }

    /// A group or an array in this one, or nothing if there is neither. An array that somebody has asked for in
    /// this way stays open, because in Python, many ask for it by its name for each batch.
    pub fn find_node(&self, name: &str) -> Result<Option<Node>> {
        let (path, far) = (self.inside(name)?, self.far.as_ref());
        if let Some(array) = self.arrays.get(&path, far) {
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
    pub(crate) fn inside(&self, name: &str) -> Result<PathBuf> {
        let is_inside = Path::new(name).components().all(|part| matches!(part, Component::Normal(_)));
        if name.is_empty() || !is_inside {
            return Err(damaged!("{}: {name:?} is not in this group", self.path.display()));
        }
        Ok(self.path.join(name))
    }
}

/// Open what is at a path. Who has an ordinary store does not wait until somebody has looked for others.
fn open<T>(path: &Path, expect: impl Fn(&Path, Option<&Arc<Files>>) -> Result<T>) -> Result<T> {
    if path.is_file() {
        return expect(path, Some(&Files::open(Arc::new(Zip::open(path)?), path)?));
    }
    let found = expect(path, None);
    if !matches!(found, Err(Error::Missing(_))) || !Ice::is_at(path) {
        return found;
    }
    expect(path, Some(&Ice::open(path, &At::default(), Vec::new())?.files(path)?))
}

/// The files of a store, which can also be one of Icechunk if it does not describe anything itself.
fn files_of(store: Arc<dyn Store>, name: PathBuf) -> Result<Arc<Files>> {
    let files = Files::open(store.clone(), &name);
    if files.as_ref().is_ok_and(|files| files.has(&name)) {
        return files;
    }
    match Ice::open_from(store, &At::default(), Vec::new()) {
        Ok(ice) => ice.files(name),
        // There is none, or the server does not say so.
        Err(Error::Missing(_) | Error::Forbidden(_)) => files,
        Err(error) => files.and(Err(error.at(name.display()))),
    }
}

/// The array at a path, if there is one, and which files say so.
pub fn find_array(path: &Path, far: Option<&Arc<Files>>, seen: &mut Seen) -> Result<Option<Array>> {
    let mut json = |name| {
        let path = path.join(name);
        if far.is_some() {
            return json(&path, far);
        }
        let (bytes, file) = disk::read(&path, LONGEST)?.unzip();
        seen.is_young |= file.as_ref().is_some_and(|file| !file.is_settled());
        seen.files.push((name, file.map(|file| file.opened())));
        bytes.map(|bytes| parse(&path, &loose::plain(bytes))).transpose()
    };
    let mut open = || match json("zarr.json")? {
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
pub fn json(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Value>> {
    read(path, far)?.map(|bytes| parse(path, &bytes)).transpose()
}

fn parse(path: &Path, bytes: &[u8]) -> Result<Value> {
    serde_json::from_slice(bytes).map_err(|error| damaged!("{}: {error}", path.display()))
}

fn is_there(path: &Path, far: Option<&Arc<Files>>) -> Result<bool> {
    match far {
        Some(far) => Ok(far.description(path)?.is_some()),
        None => Ok(path.is_file()),
    }
}

fn read(path: &Path, far: Option<&Arc<Files>>) -> Result<Option<Vec<u8>>> {
    match far {
        Some(far) => far.description(path),
        None => Ok(disk::read(path, LONGEST)?.map(|(bytes, _)| loose::plain(bytes))),
    }
}

fn map(value: Option<Value>) -> Map {
    match value {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}
