//! Stores in a zip file, which is read as if somebody far away had its files.
//!
//! Most writers of such a store do not pack its files, so a part of one is a part of the zip file as well.

use std::collections::BTreeMap;
use std::ops::{Bound, Range};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use bolide_base::array::Shared;
use bolide_base::file::Bytes;
use bolide_base::{Error, File, Result, Source};
use bolide_codecs::crc32;
use bolide_far::{Answer, Asked, Far, Part, Piece, Store, Wanted};

use crate::codec::Desk;
use crate::error::{damaged, unsupported};

/// The bytes of the head of a file, of what the list at the end says about one, and of the end itself. In front of the
/// end of a large file, there is another one, whose numbers have 64 bits, and a note that says where that is.
const HEAD: usize = 30;
const ENTRY: usize = 46;
const END: usize = 22;
const LONG_END: usize = 56;
const NOTE: usize = 20;
/// Behind the end, there can be a remark that is so long.
const REMARK: usize = u16::MAX as usize;
/// The head of a file can have so many bytes more than the list says, before somebody has to ask a server again.
const MORE: u64 = 64;

/// The files in a zip file.
pub struct Zip {
    home: Arc<Home>,
    /// By their paths, with `/` between the parts.
    entries: BTreeMap<String, Arc<Entry>>,
}

/// What has the bytes of the zip file.
enum Home {
    Here(Box<dyn Source>),
    Far(Far),
}

/// One of the files.
struct Entry {
    /// Where its head is.
    head: u64,
    /// The bytes of its name, and of what else the list says about it.
    names: u64,
    packed: u64,
    size: u64,
    method: u16,
    sum: u32,
    /// Where its bytes begin, or 0 if nobody has read its head.
    start: AtomicU64,
}

/// A file, or a part of it, that somebody wants.
struct Coming {
    home: Arc<Home>,
    entry: Arc<Entry>,
    path: String,
    /// Of the file as it was before it was packed.
    range: Range<u64>,
    /// What is on its way already, and where it begins in the zip file.
    asked: Option<(u64, Asked)>,
}

/// The answer for a file that is not there, or that nobody can have.
struct Known(Result<()>);

/// Some of the bytes that have come.
struct Slice(Piece, Range<usize>);

impl AsRef<[u8]> for Slice {
    fn as_ref(&self) -> &[u8] {
        &self.0.get()[self.1.clone()]
    }
}

impl Zip {
    /// Open a zip file on a disk.
    pub fn open(path: &Path) -> Result<Zip> {
        Zip::new(Home::Here(Box::new(File::open(path)?))).map_err(|error| error.at(path.display()))
    }

    /// The same for one that is in memory.
    pub fn of_bytes(bytes: Shared) -> Result<Zip> {
        Zip::new(Home::Here(Box::new(Bytes(bytes))))
    }

    /// The same for one on a server, which is the only file of `store`.
    pub fn open_from(store: Arc<dyn Store>) -> Result<Zip> {
        Zip::new(Home::Far(Far::new(store)))
    }

    fn new(home: Home) -> Result<Zip> {
        let (tail, start) = home.tail((REMARK + END + NOTE + LONG_END) as u64)?;
        let tail = (*tail).as_ref();
        let is_end = |at: &usize| {
            let end = tail[*at..].first_chunk::<END>();
            end.is_some_and(|end| end.starts_with(b"PK\x05\x06") && at + END + short(end, 20) as usize <= tail.len())
        };
        let none = || damaged!("this is no zip file, or it is cut off");
        let end = (0..tail.len()).rev().find(is_end).ok_or_else(none)?;
        let mut of_list = [long(&tail[end..], 12), long(&tail[end..], 16)].map(u64::from);
        let mut end_of_list = start + end as u64;
        if let Some(at) = end.checked_sub(NOTE).filter(|&at| tail[at..].starts_with(b"PK\x06\x07")) {
            let at = at.checked_sub(LONG_END).filter(|&at| tail[at..].starts_with(b"PK\x06\x06")).ok_or_else(none)?;
            of_list = [longest(&tail[at..], 40), longest(&tail[at..], 48)];
            end_of_list = start + at as u64;
        }
        let [size, place] = of_list;
        // What is in front of the list can have more bytes than it says, if somebody has put something before all of it.
        let begin = end_of_list.checked_sub(size).ok_or_else(none)?;
        let before = begin.checked_sub(place).ok_or_else(none)?;
        let list = match begin.checked_sub(start) {
            Some(at) => tail[at as usize..][..size as usize].to_vec(),
            None => (*home.read(begin..end_of_list)?).as_ref().to_vec(),
        };
        let mut entries = BTreeMap::new();
        let mut rest = &*list;
        while !rest.is_empty() {
            let (name, entry, after) = Entry::parse(rest, before)?;
            rest = after;
            // Whoever writes a file again adds it at the end, and leaves the old one where it is.
            if !name.ends_with('/') {
                entries.insert(name, Arc::new(entry));
            }
        }
        Ok(Zip { home: Arc::new(home), entries })
    }

    /// Everything that is needed to know where these files begin, for a server that takes a while for each question.
    fn find(&self, files: &[&Coming], far: &Far) -> Result<()> {
        let heads = files.iter().map(|coming| part(coming.entry.head()));
        for (coming, asked) in files.iter().zip(far.ask(&heads.collect::<Vec<_>>())?) {
            let head = asked.wait()?.ok_or_else(gone)?;
            coming.entry.find(head.get(), &coming.path).map_err(|error| error.at(&coming.path))?;
        }
        Ok(())
    }
}

impl Store for Zip {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let mut coming = Vec::with_capacity(wanted.len());
        for Wanted { path, part } in wanted {
            let Some(entry) = self.entries.get(path) else {
                coming.push(Err(Known(Ok(()))));
                continue;
            };
            let range = match *part {
                Part::Whole(most) if entry.size > most => {
                    let text = damaged!("{path}: this file has {} bytes, which are too many", entry.size);
                    coming.push(Err(Known(Err(text))));
                    continue;
                }
                Part::Whole(_) => 0..entry.size,
                Part::Last(count) => entry.size.saturating_sub(count)..entry.size,
                Part::Between(start, end) => start.min(entry.size)..end.min(entry.size).max(start.min(entry.size)),
            };
            let (home, entry) = (self.home.clone(), entry.clone());
            coming.push(Ok(Coming { home, entry, path: path.clone(), range, asked: None }));
        }
        if let Home::Far(far) = &*self.home {
            // Nobody knows where the parts of a file are before its head has come. All of a file comes with its head.
            let is_lost = |coming: &&Coming| coming.entry.start().is_none() && !coming.is_whole();
            let lost: Vec<_> = coming.iter().flatten().filter(is_lost).collect();
            self.find(&lost, far)?;
            let ranges = coming.iter().flatten().map(|coming| part(coming.place()));
            let asked = far.ask(&ranges.collect::<Vec<_>>())?;
            for (coming, asked) in coming.iter_mut().flatten().zip(asked) {
                coming.asked = Some((coming.place().start, asked));
            }
        }
        let answer = |coming| match coming {
            Ok(coming) => Box::new(coming) as Box<dyn Answer>,
            Err(known) => Box::new(known),
        };
        Ok(coming.into_iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Err(unsupported!("this is a folder, and not a file"))
    }

    fn folders(&self, path: &str) -> Result<Vec<String>> {
        Ok(folders_in(&self.entries, path))
    }
}

/// The names of the folders in a folder, from the paths of all files.
pub fn folders_in<T>(files: &BTreeMap<String, T>, path: &str) -> Vec<String> {
    let inside = if path.is_empty() { String::new() } else { format!("{path}/") };
    let (mut names, mut from) = (Vec::new(), inside.clone());
    while let Some((next, _)) = files.range::<str, _>((Bound::Included(&*from), Bound::Unbounded)).next() {
        let Some(rest) = next.strip_prefix(&inside) else { break };
        from = match rest.split_once('/') {
            Some((name, _)) => {
                names.push(name.to_owned());
                // The first sign after `/` is the end of everything in this folder.
                format!("{inside}{name}0")
            }
            None => format!("{next}\0"),
        };
    }
    // Names that go on with a sign in front of `/` come between those in a folder and the folder itself.
    names.sort();
    names.dedup();
    names
}

impl Home {
    /// So many bytes at the end, or all if there are fewer, and where they begin.
    fn tail(&self, most: u64) -> Result<(Shared, u64)> {
        let size = match self {
            Home::Here(source) => source.size(),
            Home::Far(far) => far.store().size()?,
        };
        let start = size.saturating_sub(most);
        Ok((self.read(start..size)?, start))
    }

    fn read(&self, range: Range<u64>) -> Result<Shared> {
        match self {
            Home::Here(source) => Ok(Arc::new(source.read_range(range)?)),
            Home::Far(far) => match far.ask(&[part(range)])?.pop() {
                Some(asked) => Ok(Arc::new(asked.wait()?.ok_or_else(gone)?)),
                None => Err(gone()),
            },
        }
    }
}

impl Entry {
    /// The first of the files in a list, with its name, and the rest of the list. `before` is what stands in front of
    /// everything that the zip file counts.
    fn parse(list: &[u8], before: u64) -> Result<(String, Entry, &[u8])> {
        let cut = || damaged!("the list of the files is cut off");
        let (about, rest) =
            list.split_at_checked(ENTRY).filter(|(about, _)| about.starts_with(b"PK\x01\x02")).ok_or_else(cut)?;
        let [name, more, remark] = [28, 30, 32].map(|at| usize::from(short(about, at)));
        let (name, rest) = rest.split_at_checked(name).ok_or_else(cut)?;
        let (mut more, rest) = rest.split_at_checked(more).ok_or_else(cut)?;
        let rest = rest.get(remark..).ok_or_else(cut)?;
        let names = (name.len() + more.len()) as u64;
        let mut numbers = [24, 20, 42].map(|at| u64::from(long(about, at)));
        // Numbers that do not fit there have a note of their own, one after the other.
        while more.len() >= 4 {
            let (kind, size) = (short(more, 0), usize::from(short(more, 2)));
            let (note, after) = more[4..].split_at_checked(size).ok_or_else(cut)?;
            if kind == 1 {
                let mut long = note.as_chunks::<8>().0.iter().map(|bytes| u64::from_le_bytes(*bytes));
                for number in numbers.iter_mut().filter(|number| **number == u64::from(u32::MAX)) {
                    *number = long.next().ok_or_else(cut)?;
                }
            }
            more = after;
        }
        let [size, packed, head] = numbers;
        let name = String::from_utf8_lossy(name).into_owned();
        if short(about, 8) & 1 > 0 {
            return Err(unsupported!("{name} has a password"));
        }
        let head = head.checked_add(before).ok_or_else(cut)?;
        let (method, sum) = (short(about, 10), long(about, 16));
        Ok((name, Entry { head, names, packed, size, method, sum, start: AtomicU64::new(0) }, rest))
    }

    /// Where its bytes begin, if somebody has read its head.
    fn start(&self) -> Option<u64> {
        Some(self.start.load(Relaxed)).filter(|&start| start > 0)
    }

    /// Where its head is, with the name.
    fn head(&self) -> Range<u64> {
        self.head..self.head.saturating_add(HEAD as u64 + self.names)
    }

    /// Where its bytes begin, from its head, whose own numbers are the ones that count.
    fn find(&self, head: &[u8], path: &str) -> Result<u64> {
        let head = head.split_at_checked(HEAD).filter(|(head, _)| head.starts_with(b"PK\x03\x04"));
        let (head, names) = head.ok_or_else(|| damaged!("there is no file where the list says so"))?;
        let name = names.get(..usize::from(short(head, 26)));
        // Otherwise, a chunk could stand for that of another place.
        if name.is_none_or(|name| String::from_utf8_lossy(name) != path) {
            return Err(damaged!("the list says where this file is, but it has another name there"));
        }
        let names = u64::from(short(head, 26)) + u64::from(short(head, 28));
        let start = self.head.checked_add(HEAD as u64 + names).ok_or_else(gone)?;
        self.start.store(start, Relaxed);
        Ok(start)
    }

    /// The bytes that it had before it was packed.
    fn unpack(&self, packed: &[u8]) -> Result<Vec<u8>> {
        let no_room = || Error::Memory(format!("there is no room for the {} bytes of a file", self.size));
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(usize::try_from(self.size).map_err(|_| no_room())?).map_err(|_| no_room())?;
        bytes.resize(self.size as usize, 0);
        let size = Desk::with(|desk| match self.method {
            8 => {
                // With another head and another end, this is what gzip writes.
                let head = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff];
                let end = [self.sum, self.size as u32].map(u32::to_le_bytes);
                desk.decoder.gzip(&[&head, packed, end.as_flattened()].concat(), &mut bytes)
            }
            12 => desk.decoder.bzip2(packed, &mut bytes),
            93 => desk.decoder.zstd(packed, &mut bytes),
            other => Err(unsupported!("a file is packed with method {other} of zip, which this version does not read")),
        })?;
        match size as u64 == self.size && crc32(&bytes) == self.sum {
            true => Ok(bytes),
            false => Err(wrong_sum()),
        }
    }
}

impl Coming {
    /// Whether all of the file has to come.
    fn is_whole(&self) -> bool {
        self.entry.method > 0 || self.range == (0..self.entry.size)
    }

    /// What to ask a server for: the part, or all of a file, with its head if nobody has seen that.
    fn place(&self) -> Range<u64> {
        let Entry { head, packed, .. } = *self.entry;
        match self.entry.start() {
            Some(start) if self.is_whole() => start..start.saturating_add(packed),
            Some(start) => start.saturating_add(self.range.start)..start.saturating_add(self.range.end),
            None => head..self.entry.head().end.saturating_add(MORE).saturating_add(packed),
        }
    }

    fn get(&self) -> Result<Shared> {
        let entry = &*self.entry;
        // It is on its way with as many bytes behind it as there are, so the server can have fewer.
        let here = self.asked.as_ref().map(|(at, asked)| Ok::<_, Error>((*at, asked.wait()?.ok_or_else(gone)?)));
        let here = here.transpose()?;
        let start = match (entry.start(), &here) {
            (Some(start), _) => start,
            (None, Some((at, piece))) if *at == entry.head => entry.find(piece.get(), &self.path)?,
            _ => entry.find((*self.home.read(entry.head())?).as_ref(), &self.path)?,
        };
        let wanted = if self.is_whole() { 0..entry.packed } else { self.range.clone() };
        let wanted = start.checked_add(wanted.start).zip(start.checked_add(wanted.end));
        let wanted = wanted.map(|(from, to)| from..to).ok_or_else(gone)?;
        let inside = here.and_then(|(at, piece)| {
            let from = usize::try_from(wanted.start.checked_sub(at)?).ok()?;
            let range = from..from.checked_add(usize::try_from(wanted.end - wanted.start).ok()?)?;
            (range.end <= piece.get().len()).then(|| Arc::new(Slice(piece, range)) as Shared)
        });
        let bytes = inside.map_or_else(|| self.home.read(wanted), Ok)?;
        if entry.method > 0 {
            let mut all = entry.unpack((*bytes).as_ref())?;
            all.truncate(self.range.end as usize);
            all.drain(..self.range.start as usize);
            return Ok(Arc::new(all));
        }
        if self.is_whole() && crc32((*bytes).as_ref()) != entry.sum {
            return Err(wrong_sum());
        }
        Ok(bytes)
    }
}

impl Answer for Coming {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        self.get().map(Some).map_err(|error| error.at(&self.path))
    }
}

impl Answer for Known {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        self.0.map(|()| None)
    }
}

fn wrong_sum() -> Error {
    damaged!("the checksum of this file is wrong")
}

fn gone() -> Error {
    damaged!("the zip file is not as long as it says")
}

/// A part of the zip file on a server.
fn part(range: Range<u64>) -> Wanted {
    Wanted { path: String::new(), part: Part::Between(range.start, range.end) }
}

/// The numbers from a byte on, which has to be there.
fn short(bytes: &[u8], at: usize) -> u16 {
    bytes[at..].first_chunk().map_or(0, |bytes| u16::from_le_bytes(*bytes))
}

fn long(bytes: &[u8], at: usize) -> u32 {
    bytes[at..].first_chunk().map_or(0, |bytes| u32::from_le_bytes(*bytes))
}

fn longest(bytes: &[u8], at: usize) -> u64 {
    bytes[at..].first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes))
}
