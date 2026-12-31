//! Any files are a store of Icechunk, or an error. A part of an array has the same numbers as the whole one.
//!
//!     python fuzz/seeds.py fuzz/corpus/store fuzz/corpus/ice
//!     cargo +nightly fuzz run ice -- -max_len=20000 -rss_limit_mb=4000
//!
//! The bytes are files: one byte with the length of its name, the name, two bytes with the size, and what is in it.

#![no_main]

use std::sync::Arc;

use bolide_base::Result;
use bolide_base::array::Shared;
use bolide_far::{Answer, Part, Store, Wanted};
use libfuzzer_sys::fuzz_target;
use torchzarr::{Array, At, Dates, Elsewhere, Group, Ice, Node, Place, Span};

/// No array is read that is larger, and none with larger chunks.
const MOST: usize = 1 << 20;

struct Files(Vec<(String, Vec<u8>)>);

struct Here(Option<Vec<u8>>);

impl Answer for Here {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        Ok(self.0.map(|bytes| Arc::new(bytes) as Shared))
    }
}

impl Files {
    fn find(&self, path: &str) -> Option<&[u8]> {
        let here = self.0.iter().find(|(name, _)| name == path);
        // The names in the files change as well, so others lead to something too.
        let number = path.bytes().fold(7usize, |all, byte| all.wrapping_mul(31).wrapping_add(byte.into()));
        let other = || self.0.get(number % (self.0.len() + 1)).filter(|_| path.contains('/') && !path.contains("ref"));
        here.or_else(other).map(|(_, bytes)| &**bytes)
    }
}

impl Store for Files {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let answer = |wanted: &Wanted| {
            let bytes = self.find(&wanted.path).map(|bytes| {
                let len = bytes.len();
                let at = |place: u64| usize::try_from(place).unwrap_or(len).min(len);
                match wanted.part {
                    Part::Whole(most) => bytes[..at(most.saturating_add(1))].to_vec(),
                    Part::Last(count) => bytes[len - at(count)..].to_vec(),
                    Part::Between(start, end) => bytes[at(start)..at(end).max(at(start))].to_vec(),
                }
            });
            Box::new(Here(bytes)) as Box<dyn Answer>
        };
        Ok(wanted.iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Err(bolide_base::Error::Unsupported("this is a folder".into()))
    }
}

fn look(array: &Array) -> Result<()> {
    let count = |shape: &[usize]| shape.iter().try_fold(1usize, |all, &n| all.checked_mul(n)).unwrap_or(usize::MAX);
    let Some(size) = array.form.size() else { return Ok(()) };
    if array.is_empty() || count(&array.shape) > MOST / size || count(array.chunks()) > MOST {
        return Ok(());
    }
    let mut all = vec![0; array.len() * size];
    array.read(&Span::whole(&array.shape), &mut all, 1)?;
    // The second half of the first axis.
    let Some(&length) = array.shape.first() else { return Ok(()) };
    let mut spans = Span::whole(&array.shape);
    spans[0] = Span { start: length / 2, count: length - length / 2, step: 1 };
    let from = all.len() / length * (length / 2);
    let mut part = vec![0; all.len() - from];
    array.read(&spans, &mut part, 1).expect("all of it could be read");
    assert!(part == all[from..]);
    Ok(())
}

fn walk(group: &Group, depth: usize) -> Result<()> {
    for name in group.names()?.iter().take(20) {
        match group.find_node(name) {
            Ok(Some(Node::Array(array))) => drop(look(&array)),
            Ok(Some(Node::Group(group))) if depth > 0 => drop(walk(&group, depth - 1)),
            _ => {}
        }
    }
    Ok(())
}

fuzz_target!(|bytes: &[u8]| {
    let (mut files, mut rest) = (Vec::new(), bytes);
    while let Some((&length, after)) = rest.split_first() {
        let (name, after) = after.split_at(after.len().min(length.into()));
        let Some((size, after)) = after.split_first_chunk() else { break };
        let (file, after) = after.split_at(after.len().min(usize::from(u16::from_le_bytes(*size))));
        files.push((String::from_utf8_lossy(name).into_owned(), file.to_vec()));
        rest = after;
    }
    let files = Arc::new(Files(files));
    let place = |prefix: &str, dates| Elsewhere { prefix: prefix.into(), place: Place::Store(files.clone()), dates };
    let elsewhere = vec![place("s3://bucket", Dates::Unknown), place("https://", Dates::Store(files.clone()))];
    if let Ok(node) = Ice::open_from(files.clone(), &At::default(), elsewhere).and_then(|ice| ice.node("memory")) {
        let _ = match node {
            Node::Array(array) => look(&array),
            Node::Group(group) => walk(&group, 3),
        };
    }
});
