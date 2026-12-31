//! What is known about the files of a store that is not on a disk of this machine: which descriptions there are.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

use bolide_base::lock::Lock;
use bolide_base::{Result, Version};
use bolide_far::{Asked, Far, Part, Piece, Store, Wanted, Written};
use serde_json::value::RawValue;

use crate::error::damaged;
use crate::group::LONGEST;
use crate::loose;

/// The files with descriptions that a folder can have.
const DESCRIPTIONS: [&str; 4] = ["zarr.json", ".zarray", ".zgroup", ".zattrs"];

/// So many files are deleted at the same time.
const TOGETHER: usize = 1024;

/// The files of a store of groups and arrays.
pub struct Files {
    far: Far,
    /// What to call it when something is wrong. It is in front of the paths of all groups and arrays.
    name: PathBuf,
    known: Lock<Known>,
    /// How often somebody has written here in this process.
    changes: AtomicU64,
    /// The name of the version that this is, if the store keeps the older ones too.
    snapshot: Option<String>,
    /// Whether the store has no place for a chunk that is behind the end of its array.
    grows_first: AtomicBool,
}

/// The descriptions that have come, by the paths of their files.
#[derive(Default)]
struct Known {
    /// Those of everything, if the store has them in one place.
    all: Option<HashMap<String, Box<RawValue>>>,
    /// Those that somebody has asked for, if it has not.
    found: HashMap<String, Option<Vec<u8>>>,
}

impl std::fmt::Debug for Files {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name.display())
    }
}

impl Files {
    pub fn open(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Arc<Files>> {
        Files::new(store, name.into(), None)
    }

    /// The same for one version of a store.
    pub fn of_version(store: Arc<dyn Store>, name: impl Into<PathBuf>, snapshot: String) -> Result<Arc<Files>> {
        Files::new(store, name.into(), Some(snapshot))
    }

    fn new(store: Arc<dyn Store>, name: PathBuf, snapshot: Option<String>) -> Result<Arc<Files>> {
        let (known, changes) = (Lock::default(), AtomicU64::new(0));
        let files = Files { far: Far::new(store), name, known, changes, snapshot, grows_first: AtomicBool::new(false) };
        let explain = |error| damaged!("{}: {error}", files.name.display());
        // Which version it is shows in the answers. All of them together cost one round trip.
        let summary = files.far.ask(&[file(".zmetadata")])?;
        let _others = files.ask_about("")?;
        if let Some(bytes) = files.description(&files.name.join("zarr.json"))? {
            let fields: BTreeMap<String, &RawValue> = serde_json::from_slice(&bytes).map_err(explain)?;
            let about = fields.get("consolidated_metadata").map(|text| text.get());
            if let Some(about) = about.filter(|text| *text != "null") {
                let about: Summary = serde_json::from_str(about).map_err(explain)?;
                let texts = about.metadata.into_iter();
                let mut all: HashMap<_, _> = texts.map(|(name, text)| (join(&name, "zarr.json"), text)).collect();
                all.insert("zarr.json".into(), serde_json::from_slice(&bytes).map_err(explain)?);
                files.known.lock().all = Some(all);
            }
        } else if let Ok(Some(bytes)) = summary[0].wait() {
            let about: Summary = serde_json::from_slice(&loose::plain(bytes.get().to_vec())).map_err(explain)?;
            files.known.lock().all = Some(about.metadata);
        }
        Ok(Arc::new(files))
    }

    pub fn name(&self) -> &Path {
        &self.name
    }

    pub fn snapshot(&self) -> Option<&str> {
        self.snapshot.as_deref()
    }

    pub fn grows_first(&self) -> &AtomicBool {
        &self.grows_first
    }

    /// The path of something in the store, from its name with that of the store in front of it. On Windows, paths have
    /// other signs between their parts.
    fn inside(&self, path: &Path) -> String {
        let path = path.strip_prefix(&self.name).unwrap_or(path);
        let parts: Vec<_> = path.iter().map(|part| part.to_string_lossy()).collect();
        parts.join("/")
    }

    /// Ask for all files at a path that can have a description, unless they are known.
    fn ask_about(&self, folder: &str) -> Result<Vec<Asked>> {
        let is_known = |known: &Known| known.all.is_some() || known.found.contains_key(&join(folder, DESCRIPTIONS[0]));
        if is_known(&self.known.lock()) {
            return Ok(Vec::new());
        }
        self.far.ask(&files_in(folder))
    }

    /// Ask for the description of a group or an array. If that fails, so will reading.
    pub fn ask_about_all(&self, path: &Path) -> Vec<Asked> {
        self.ask_about(&self.inside(path)).unwrap_or_default()
    }

    /// Whether there is a group or an array at a path.
    pub fn has(&self, path: &Path) -> bool {
        let is_there = |name: &&str| self.description(&path.join(name)).is_ok_and(|text| text.is_some());
        DESCRIPTIONS[..3].iter().any(is_there)
    }

    /// A file with a description, if there is one.
    pub fn description(&self, path: &Path) -> Result<Option<Vec<u8>>> {
        let path = self.inside(path);
        let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
        loop {
            {
                let known = self.known.lock();
                if let Some(all) = &known.all {
                    return Ok(all.get(&path).map(|text| text.get().as_bytes().to_vec()));
                }
                if let Some(found) = known.found.get(&path) {
                    return Ok(found.clone());
                }
            }
            let before = self.version();
            let found = answers(&self.far.ask(&files_in(folder))?)?;
            let mut known = self.known.lock();
            // If somebody has written a description meanwhile, this may be the old one.
            if self.version() == before {
                known.found.extend(files_in(folder).map(|file| file.path).into_iter().zip(found));
            }
        }
    }

    /// Ask again for the descriptions that a group or an array has, before somebody changes them.
    pub fn look_again(&self, folder: &Path) -> Result<()> {
        let wanted = files_in(&self.inside(folder));
        let found = wanted.each_ref().map(|file| file.path.clone()).into_iter().zip(answers(&self.far.ask(&wanted)?)?);
        let mut known = self.known.lock();
        if known.all.is_none() {
            known.found.extend(found);
            return Ok(());
        }
        found.into_iter().try_for_each(|(path, found)| known.set(path, found))
    }

    /// Whoever wants to know what there is asks the server for each description from now on.
    pub fn forget(&self) {
        *self.known.lock() = Known::default();
    }

    /// Write a description.
    pub fn describe(&self, path: &Path, text: Vec<u8>) -> Result<()> {
        let path = self.inside(path);
        let written = self.far.put(vec![(path.clone(), text.clone())])?;
        written.into_iter().try_for_each(Written::wait)?;
        self.has_changed();
        self.known.lock().set(path, Some(loose::plain(text)))
    }

    /// Write the files of chunks, and do not wait for any.
    pub fn put(&self, files: Vec<(PathBuf, Vec<u8>)>) -> Result<Vec<Written>> {
        self.far.put(files.into_iter().map(|(path, bytes)| (self.inside(&path), bytes)).collect())
    }

    /// Delete files, of which some may not be there.
    pub fn delete(&self, paths: impl Iterator<Item = PathBuf>) -> Result<()> {
        let paths: Vec<_> = paths.map(|path| self.inside(&path)).collect();
        for paths in paths.chunks(TOGETHER) {
            self.far.delete(paths)?;
            let mut known = self.known.lock();
            paths.iter().try_for_each(|path| known.set(path.clone(), None))?;
        }
        self.has_changed();
        Ok(())
    }

    /// Nothing that anybody has read before counts any more. Whoever has written something says so when it is there.
    pub fn has_changed(&self) {
        self.changes.fetch_add(1, SeqCst);
    }

    /// Files on servers have no versions. This one is another one after each write of this process.
    pub fn version(&self) -> Version {
        let changed_ns = self.changes.load(SeqCst) as i64;
        Version { device: 0, inode: 0, size: 0, modified_ns: 0, changed_ns }
    }

    /// The names of all folders at a path.
    pub fn folders(&self, path: &Path) -> Result<Vec<String>> {
        let path = self.inside(path);
        let known = self.known.lock();
        let Some(all) = &known.all else {
            drop(known);
            return self.far.store().folders(&path);
        };
        let inside = |file: &String| {
            let rest = match path.is_empty() {
                true => file,
                false => file.strip_prefix(&path)?.strip_prefix('/')?,
            };
            rest.split_once('/').map(|(name, _)| name.to_owned())
        };
        let names: HashSet<_> = all.keys().filter_map(inside).collect();
        Ok(names.into_iter().collect())
    }

    /// What to ask for to get a part of the file with this path.
    pub fn wanted(&self, path: &Path, part: Part) -> Wanted {
        Wanted { path: self.inside(path), part }
    }

    /// Ask for all of these that are not on their way yet.
    pub fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Asked>> {
        self.far.ask(wanted)
    }
}

impl Known {
    fn set(&mut self, path: String, text: Option<Vec<u8>>) -> Result<()> {
        match (&mut self.all, text) {
            (Some(all), Some(text)) => {
                let about = serde_json::from_slice(&text).map_err(|error| damaged!("{path}: {error}"))?;
                all.insert(path, about);
            }
            (Some(all), None) => _ = all.remove(&path),
            // The others in this folder are not known only because this one is.
            (None, text) => {
                if let Some(found) = self.found.get_mut(&path) {
                    *found = text;
                }
            }
        }
        Ok(())
    }
}

/// What has come for the files of a folder with a description.
fn answers(asked: &[Asked]) -> Result<Vec<Option<Vec<u8>>>> {
    let answers: Vec<_> = asked.iter().map(Asked::wait).collect();
    // Some servers do not say that there is no such file, but that nobody may read it. That does not matter if there is
    // another description.
    if !answers.iter().any(|answer| matches!(answer, Ok(Some(_)))) {
        answers.iter().try_for_each(|answer| answer.clone().map(drop))?;
    }
    let found = |answer: Result<Option<Piece>>| answer.ok().flatten().map(|bytes| loose::plain(bytes.get().to_vec()));
    Ok(answers.into_iter().map(found).collect())
}

/// What a store says about everything in it.
#[derive(serde::Deserialize)]
struct Summary {
    metadata: HashMap<String, Box<RawValue>>,
}

/// All descriptions that a folder can have.
fn files_in(folder: &str) -> [Wanted; 4] {
    DESCRIPTIONS.map(|name| file(&join(folder, name)))
}

/// A description, which is much shorter than this.
fn file(path: &str) -> Wanted {
    Wanted { path: path.to_owned(), part: Part::Whole(LONGEST) }
}

fn join(folder: &str, name: &str) -> String {
    match folder.is_empty() {
        true => name.to_owned(),
        false => format!("{folder}/{name}"),
    }
}
