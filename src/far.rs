//! What is known about the files of a store that is not on a disk of this machine: which descriptions there are.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::Result;
use bolide_base::lock::Lock;
use bolide_far::{Asked, Far, Part, Store, Wanted};
use serde_json::value::RawValue;

use crate::error::damaged;
use crate::group::LONGEST;

/// The files with descriptions that a folder can have.
const DESCRIPTIONS: [&str; 4] = ["zarr.json", ".zarray", ".zgroup", ".zattrs"];

/// The files of a store of groups and arrays.
pub struct Files {
    far: Far,
    /// What to call it when something is wrong. It is in front of the paths of all groups and arrays.
    name: PathBuf,
    /// The descriptions of everything, by the paths of their files, if the store has them in one place.
    all: Option<HashMap<String, Box<RawValue>>>,
    /// Those that somebody has asked for, if it has not.
    found: Lock<HashMap<String, Option<Vec<u8>>>>,
}

impl std::fmt::Debug for Files {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name.display())
    }
}

impl Files {
    pub fn open(store: Arc<dyn Store>, name: impl Into<PathBuf>) -> Result<Arc<Files>> {
        let mut files = Files { far: Far::new(store), name: name.into(), all: None, found: Lock::default() };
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
                files.all = Some(all);
            }
        } else if let Ok(Some(bytes)) = summary[0].wait() {
            let about: Summary = serde_json::from_slice(bytes.get()).map_err(explain)?;
            files.all = Some(about.metadata);
        }
        Ok(Arc::new(files))
    }

    pub fn name(&self) -> &Path {
        &self.name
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
        if self.all.is_some() || self.found.lock().contains_key(&join(folder, DESCRIPTIONS[0])) {
            return Ok(Vec::new());
        }
        self.far.ask(&DESCRIPTIONS.map(|name| file(&join(folder, name))))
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
        if let Some(all) = &self.all {
            return Ok(all.get(&path).map(|text| text.get().as_bytes().to_vec()));
        }
        if let Some(found) = self.found.lock().get(&path) {
            return Ok(found.clone());
        }
        let folder = path.rsplit_once('/').map_or("", |(folder, _)| folder);
        let answers: Vec<_> = self.ask_about(folder)?.iter().map(Asked::wait).collect();
        // Some servers do not say that there is no such file, but that nobody may read it. That does not matter if there
        // is another description.
        if !answers.iter().any(|answer| matches!(answer, Ok(Some(_)))) {
            answers.iter().try_for_each(|answer| answer.clone().map(drop))?;
        }
        let answers = answers.into_iter().map(|answer| answer.ok().flatten().map(|bytes| bytes.get().to_vec()));
        let mut found = self.found.lock();
        found.extend(DESCRIPTIONS.iter().map(|name| join(folder, name)).zip(answers));
        Ok(found.get(&path).cloned().flatten())
    }

    /// The names of all folders at a path.
    pub fn folders(&self, path: &Path) -> Result<Vec<String>> {
        let path = self.inside(path);
        let Some(all) = &self.all else {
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

/// What a store says about everything in it.
#[derive(serde::Deserialize)]
struct Summary {
    metadata: HashMap<String, Box<RawValue>>,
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
