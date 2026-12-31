//! Who has the files with chunks: the store itself, or a place that its addresses lead to.

use std::collections::BTreeSet;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::array::Shared;
use bolide_base::steady::steady;
use bolide_base::{Result, Source, Version};
use bolide_far::{Answer, Asked, Far, Part, Store, Wanted};

use crate::disk;
use crate::error::{damaged, unsupported};

/// Files that are not in the store itself, although it has chunks in them, and who has these files.
pub struct Elsewhere {
    /// What their addresses begin with, such as `s3://bucket/files`.
    pub prefix: String,
    pub place: Place,
    pub dates: Dates,
}

/// Who has some files.
pub enum Place {
    /// A folder or a file on a disk.
    Path(PathBuf),
    Store(Arc<dyn Store>),
}

/// What tells whether somebody has changed a file since the store has a chunk in it. Then nobody gets that chunk.
pub enum Dates {
    /// Nothing, for example because these are copies.
    Unknown,
    /// The system, for files on a disk.
    System,
    /// Another store. For the path of a file, it has a text in JSON with the `etag` of that file, and with the seconds
    /// from 1970 to when it was `modified`. Either of them can be null.
    Store(Arc<dyn Store>),
}

/// Somebody who has files.
pub struct Home {
    pub far: Far,
    /// Where they are if they are on a disk.
    pub folder: Option<PathBuf>,
    dates: Option<Far>,
    /// Whether the system tells when the files have changed.
    is_system: bool,
}

/// What somebody says about a file.
#[derive(Clone, Default, PartialEq, serde::Deserialize)]
pub struct About {
    pub etag: Option<String>,
    pub modified: Option<f64>,
}

/// Some bytes of a file that somebody has.
pub struct Coming {
    pub path: String,
    pub range: Range<u64>,
    asked: Option<Asked>,
    /// What was known of the file when the store got the chunk, and who knows what is so now.
    then: About,
    now: Now,
}

enum Now {
    Unknown,
    Asked(Asked),
    /// The system has it, under this path.
    System(PathBuf),
}

impl Home {
    pub fn new(place: Place, dates: Dates) -> Home {
        let (far, folder) = match place {
            Place::Path(path) => (Far::new(Arc::new(Folder(path.clone()))), Some(path)),
            Place::Store(store) => (Far::new(store), None),
        };
        let is_system = matches!(dates, Dates::System);
        let dates = if let Dates::Store(store) = dates { Some(Far::new(store)) } else { None };
        Home { far, folder, dates, is_system }
    }

    /// Ask for all of these at once, and for what is so of their files now, if anything was known of them before.
    pub fn ask<'a>(&self, coming: impl Iterator<Item = &'a mut Coming>) -> Result<()> {
        let mut coming: Vec<_> = coming.collect();
        let part = |coming: &&mut Coming| {
            let part = Part::Between(coming.range.start, coming.range.end);
            Wanted { path: coming.path.clone(), part }
        };
        let asked = self.far.ask(&coming.iter().map(part).collect::<Vec<_>>())?;
        for (coming, asked) in coming.iter_mut().zip(asked) {
            coming.asked = Some(asked);
        }
        coming.retain(|coming| coming.then != About::default());
        if let (Some(folder), true) = (&self.folder, self.is_system) {
            coming.iter_mut().for_each(|coming| coming.now = Now::System(folder.join(&coming.path)));
        }
        let Some(dates) = &self.dates else { return Ok(()) };
        let about = |path: &String| Wanted { path: path.clone(), part: Part::Whole(1 << 16) };
        let files: BTreeSet<_> = coming.iter().map(|coming| &coming.path).collect();
        // One question for each file is enough. All others find that one on its way.
        let _on_its_way = dates.ask(&files.into_iter().map(about).collect::<Vec<_>>())?;
        let asked = dates.ask(&coming.iter().map(|coming| about(&coming.path)).collect::<Vec<_>>())?;
        for (coming, asked) in coming.iter_mut().zip(asked) {
            coming.now = Now::Asked(asked);
        }
        Ok(())
    }
}

impl Coming {
    pub fn new(path: String, range: Range<u64>, then: About) -> Coming {
        Coming { path, range, asked: None, then, now: Now::Unknown }
    }

    pub fn wait(self) -> Result<Shared> {
        let Coming { path, range, asked, then, now } = self;
        let missing = || damaged!("its bytes are in {path}, and there is no such file");
        let piece = asked.map(|asked| asked.wait()).transpose()?.flatten().ok_or_else(missing)?;
        if piece.get().len() as u64 != range.end - range.start {
            return Err(damaged!("its bytes are in {path}, which is too short"));
        }
        let now = match now {
            Now::Unknown => About::default(),
            Now::Asked(asked) => {
                let text = asked.wait()?.ok_or_else(missing)?;
                serde_json::from_slice(text.get()).map_err(|error| damaged!("the date of {path}: {error}"))?
            }
            Now::System(path) => {
                let seconds = Version::at(&path)?.modified_ns as f64 / 1e9;
                About { etag: None, modified: Some(seconds) }
            }
        };
        match now.is_other(&then) {
            true => Err(damaged!("its bytes are in {path}, which somebody has changed since then")),
            false => Ok(Arc::new(piece)),
        }
    }
}

impl About {
    /// Whether this is not the file that it was `then`. What nobody knows is no reason to say so.
    fn is_other(&self, then: &About) -> bool {
        let etags = self.etag.as_ref().zip(then.etag.as_ref());
        let dates = self.modified.zip(then.modified);
        // The store has whole seconds.
        etags.is_some_and(|(now, then)| now.trim_matches('"') != then.trim_matches('"'))
            || dates.is_some_and(|(now, then)| now.floor() > then)
    }
}

/// The files of a folder on a disk.
struct Folder(PathBuf);

/// One that somebody will read.
struct Reading(PathBuf, Part);

impl Store for Folder {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let answer = |Wanted { path, part }: &Wanted| {
            let path = if path.is_empty() { self.0.clone() } else { self.0.join(path) };
            Box::new(Reading(path, *part)) as Box<dyn Answer>
        };
        Ok(wanted.iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Err(unsupported!("this is a folder, and not a file"))
    }
}

impl Answer for Reading {
    /// Whoever waits reads. So several threads can do that at the same time.
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        let Reading(path, part) = *self;
        let (start, end) = match part {
            Part::Whole(most) => return Ok(disk::read(&path, most)?.map(|(bytes, _)| Arc::new(bytes) as Shared)),
            Part::Last(_) => return Err(unsupported!("nobody needs the end of these files")),
            Part::Between(start, end) => (start, end),
        };
        let read = || {
            let Some(file) = disk::open(&path)? else { return Ok(None) };
            if end > file.size() {
                return Err(damaged!("{}: this file is too short, or somebody has changed it", path.display()));
            }
            let bytes = file.read_range(start..end)?;
            file.file().check()?;
            Ok(Some(bytes))
        };
        Ok(steady(read)?.map(|bytes| Arc::new(bytes) as Shared))
    }
}

/// The path of a file, whose address may have some signs as `%20`. What stands behind `?` or `#` is no part of it.
pub fn decoded(path: &str) -> Result<String> {
    let mut rest = path.split(['?', '#']).next().unwrap_or_default().as_bytes();
    let mut bytes = Vec::with_capacity(rest.len());
    while let Some((&first, after)) = rest.split_first() {
        let number = after.get(..2).and_then(|digits| str::from_utf8(digits).ok());
        let number = number.filter(|_| first == b'%').and_then(|digits| u8::from_str_radix(digits, 16).ok());
        bytes.push(number.unwrap_or(first));
        rest = if number.is_some() { &after[2..] } else { after };
    }
    String::from_utf8(bytes).map_err(|_| damaged!("the address {path:?} is no text"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signs_in_addresses() {
        for (path, expected) in [("a%20b/c%C3%A9", "a b/cé"), ("a%2", "a%2"), ("%zz%41", "%zzA"), ("a?b#c", "a")] {
            assert_eq!(decoded(path).unwrap(), expected);
        }
        assert!(decoded("%ff").is_err());
    }

    #[test]
    fn files_that_are_others() {
        let about = |etag: Option<&str>, modified| About { etag: etag.map(str::to_owned), modified };
        let then = about(Some("\"ab\""), Some(5.0));
        for (now, is_other) in [
            (about(None, None), false),
            (about(Some("ab"), None), false),
            (about(Some("a"), Some(5.0)), true),
            (about(None, Some(5.9)), false),
            (about(None, Some(6.0)), true),
            (about(None, Some(-1.0)), false),
        ] {
            assert_eq!(now.is_other(&then), is_other);
        }
    }
}
