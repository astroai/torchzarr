//! Where the bytes of a chunk are: in a file of their own, or in a file with many chunks, which Zarr calls a shard.
//!
//! A shard has a table with the place of each chunk, at its start or at its end.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::lock::Lock;
use bolide_base::recent::Recent;
use bolide_base::steady::{print, steady_by};
use bolide_base::{Error, Result, Source, Version};
use bolide_far::{Part, Piece};
use bolide_gather::{Disk, Origin};
use serde_json::Value;

use crate::ahead::Ahead;
use crate::array::list;
use crate::codec::{Codec, Codecs};
use crate::error::{damaged, unsupported};

/// One read keeps at most so many shards open.
const MOST_OPEN: usize = 64;

/// How the shards of an array look.
pub struct Shards {
    /// So many chunks does a shard have along each axis.
    counts: Vec<usize>,
    /// So many shards does the array have along each axis.
    grid: Vec<usize>,
    /// What has happened to the table before it was written.
    codecs: Codecs,
    starts_with_table: bool,
    /// The tables that somebody has read, by the numbers of their shards.
    tables: Recent<usize, Arc<Table>>,
}

/// The first byte and the size of every chunk in a shard.
pub struct Table {
    chunks: Vec<[u64; 2]>,
    /// Of the file that it comes from.
    version: Version,
}

/// What one read has open.
#[derive(Default)]
pub struct Opened {
    /// By the numbers of the shards.
    shards: Lock<HashMap<usize, Option<Arc<Shard>>>>,
    /// The chunks that it needs from a server.
    pub ahead: Option<Ahead>,
}

pub struct Shard {
    /// None if it is in a store that is not on a disk.
    file: Option<Arc<Disk>>,
    table: Arc<Table>,
}

/// The bytes of one chunk.
pub struct Chunk {
    home: Home,
    range: Range<u64>,
}

enum Home {
    Disk(Arc<Disk>),
    /// It has come from a server, where its file has this path.
    Memory(Piece, PathBuf),
}

/// The version of all files on servers, because they do not have any.
pub const FAR: Version = Version { device: 0, inode: 0, size: 0, modified_ns: 0, changed_ns: 0 };

/// The bytes that a table has for each chunk.
const PLACE: usize = 16;
/// What it has for chunks that nobody wrote.
const NOBODY: [u64; 2] = [u64::MAX; 2];

impl std::fmt::Debug for Shards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} chunks each", self.counts)
    }
}

impl Shards {
    /// From what the array says about them. It has this shape, and shards of the shape `whole` with chunks of the shape
    /// `chunk`.
    pub fn new(about: &Value, shape: &[usize], whole: &[usize], chunk: &[usize]) -> Result<Shards> {
        let is_whole = |(&whole, &chunk): (&usize, &usize)| chunk > 0 && whole > 0 && whole.is_multiple_of(chunk);
        if whole.len() != shape.len() || chunk.len() != shape.len() || !whole.iter().zip(chunk).all(is_whole) {
            return Err(damaged!("chunks of {chunk:?} do not fill shards of {whole:?}"));
        }
        let counts: Vec<_> = whole.iter().zip(chunk).map(|(whole, chunk)| whole / chunk).collect();
        let bytes = counts.iter().try_fold(PLACE, |all, &count| all.checked_mul(count));
        if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
            return Err(damaged!("no shard has {counts:?} chunks"));
        }
        let codecs = Codecs::version_3(list(about.get("index_codecs")), 1)?;
        if codecs.codec != Codec::Nothing || codecs.shuffled.is_some() {
            return Err(unsupported!("the tables of shards are compressed"));
        }
        let starts_with_table = match about.get("index_location").and_then(Value::as_str) {
            Some("start") => true,
            Some("end") | None => false,
            Some(other) => return Err(unsupported!("the tables of shards are at the {other}")),
        };
        Ok(Shards {
            counts,
            grid: shape.iter().zip(whole).map(|(n, whole)| n.div_ceil(*whole)).collect(),
            codecs,
            starts_with_table,
            tables: Recent::default(),
        })
    }

    /// Where on each axis the shard is that has a chunk, and which of its chunks that is. `place` is that of the chunk.
    pub fn split(&self, place: &[usize]) -> (Vec<usize>, usize) {
        let inside = place.iter().zip(&self.counts).map(|(place, count)| place % count);
        let shard = place.iter().zip(&self.counts).map(|(place, count)| place / count);
        (shard.collect(), number(inside, &self.counts))
    }

    pub fn counts(&self) -> &[usize] {
        &self.counts
    }

    /// The number of a shard among all of them.
    pub fn number(&self, shard: &[usize]) -> usize {
        number(shard.iter().copied(), &self.grid)
    }

    /// Open the shard with this number, if there is such a file.
    pub fn open(&self, number: usize, path: &Path) -> Result<Option<Shard>> {
        let once = || {
            let Some(file) = open(path)? else { return Ok(None) };
            let shard = self.with_table(number, file.clone());
            // If the table is at the end, it is somewhere else when the file gets longer.
            file.file().check()?;
            shard.map(Some)
        };
        steady_by(once, |shard| print(&shard.as_ref().map(|shard| &shard.table.chunks)))
    }

    fn with_table(&self, number: usize, file: Arc<Disk>) -> Result<Shard> {
        let known = self.tables.get(number).filter(|table| table.version == file.file().opened());
        let table = match known {
            Some(table) => table,
            None => {
                let table = self.read(&file).map_err(|error| error.at(file.file().path().display()))?;
                let table = Arc::new(table);
                if file.file().is_settled() {
                    self.keep(number, &table);
                }
                table
            }
        };
        Ok(Shard { file: Some(file), table })
    }

    fn keep(&self, number: usize, table: &Arc<Table>) {
        let memory = size_of_val(&*table.chunks);
        self.tables.keep(number, table.clone(), memory, true);
    }

    fn read(&self, file: &Disk) -> Result<Table> {
        let size = self.table_bytes();
        // The table has to fit before there is any memory for it.
        let Some(start) = file.size().checked_sub(size) else {
            let count: usize = self.counts.iter().product();
            return Err(damaged!("a file with {count} chunks has only {} bytes", file.size()));
        };
        let start = if self.starts_with_table { 0 } else { start };
        self.table(&file.read_range(start..start + size)?, file.file().opened())
    }

    fn table_bytes(&self) -> u64 {
        let count: usize = self.counts.iter().product();
        self.codecs.stored(PLACE * count) as u64
    }

    fn table(&self, bytes: &[u8], version: Version) -> Result<Table> {
        let number = |bytes| match self.codecs.is_swapped {
            true => u64::from_ne_bytes(bytes).swap_bytes(),
            false => u64::from_ne_bytes(bytes),
        };
        let numbers = self.codecs.checked(bytes)?.as_chunks().0.iter().copied().map(number);
        let numbers: Vec<_> = numbers.collect();
        Ok(Table { chunks: numbers.as_chunks().0.to_vec(), version })
    }

    /// Where the table is in the file of a shard.
    pub fn place_of_table(&self) -> Part {
        match self.starts_with_table {
            true => Part::Between(0, self.table_bytes()),
            false => Part::Last(self.table_bytes()),
        }
    }

    /// A shard on a server, if its table is known.
    pub fn known(&self, number: usize) -> Option<Shard> {
        let table = self.tables.get(number)?;
        Some(Shard { file: None, table })
    }

    /// A shard on a server that has sent its table.
    pub fn received(&self, number: usize, table: &[u8]) -> Result<Shard> {
        let table = Arc::new(self.table(table, FAR)?);
        self.keep(number, &table);
        Ok(Shard { file: None, table })
    }
}

impl Opened {
    /// The shard with this number. `open` opens it, if this has not happened yet.
    pub fn shard(&self, number: usize, open: impl FnOnce() -> Result<Option<Shard>>) -> Result<Option<Arc<Shard>>> {
        if let Some(shard) = self.shards.lock().get(&number) {
            return Ok(shard.clone());
        }
        // Two threads can do this at the same time. That is better than to let all others wait.
        let shard = open()?.map(Arc::new);
        let mut shards = self.shards.lock();
        if shards.len() >= MOST_OPEN {
            shards.clear();
        }
        shards.insert(number, shard.clone());
        Ok(shard)
    }

    pub fn forget(&self, number: usize) {
        self.shards.lock().remove(&number);
    }

    pub fn get(&self, number: usize) -> Option<Option<Arc<Shard>>> {
        self.shards.lock().get(&number).cloned()
    }

    /// Keep a shard for as long as this read needs. That is no open file.
    pub fn insert(&self, number: usize, shard: Option<Arc<Shard>>) {
        self.shards.lock().insert(number, shard);
    }
}

impl Shard {
    /// The bytes of the file with a chunk, if somebody wrote it.
    pub fn place(&self, number: usize) -> Result<Option<Range<u64>>> {
        let place @ [start, size] = self.table.chunks[number];
        if place == NOBODY {
            return Ok(None);
        }
        let most = self.file.as_ref().map_or(u64::MAX, |file| file.size());
        match start.checked_add(size).filter(|&end| end <= most) {
            Some(end) => Ok(Some(start..end)),
            None => Err(damaged!("{size} bytes from byte {start} on are not in this file")),
        }
    }

    pub fn chunk(&self, number: usize) -> Result<Option<Chunk>> {
        let Some(file) = &self.file else { return Ok(None) };
        let place = self.place(number);
        let place = place.map_err(|error| error.at(file.file().path().display()))?;
        Ok(place.map(|range| Chunk { home: Home::Disk(file.clone()), range }))
    }
}

impl Chunk {
    /// The chunk that has a file of its own, if somebody wrote it.
    pub fn open(path: &Path) -> Result<Option<Chunk>> {
        let chunk = |file: Arc<Disk>| Chunk { range: 0..file.size(), home: Home::Disk(file) };
        Ok(open(path)?.map(chunk))
    }

    pub fn from_afar(bytes: Piece, path: PathBuf) -> Chunk {
        Chunk { range: 0..bytes.get().len() as u64, home: Home::Memory(bytes, path) }
    }

    /// The file that it is in, if that is on a disk.
    pub fn disk(&self) -> Option<&Arc<Disk>> {
        match &self.home {
            Home::Disk(file) => Some(file),
            Home::Memory(..) => None,
        }
    }

    /// All of it, if it is in memory.
    pub fn bytes(&self) -> Option<&[u8]> {
        match &self.home {
            Home::Disk(_) => None,
            Home::Memory(bytes, _) => Some(bytes.get()),
        }
    }

    /// The same as something that one can read from, at the places that [`Chunk::place`] gives.
    pub fn origin(&self) -> Arc<dyn Origin> {
        match &self.home {
            Home::Disk(file) => file.clone(),
            Home::Memory(bytes, _) => Arc::new(Bytes(Arc::new(bytes.clone()))),
        }
    }

    pub fn path(&self) -> &Path {
        match &self.home {
            Home::Disk(file) => file.file().path(),
            Home::Memory(_, path) => path,
        }
    }

    pub fn version(&self) -> Version {
        self.disk().map_or(FAR, |file| file.file().opened())
    }

    /// Whether no change of its file can go unnoticed. On a server, nobody would notice any.
    pub fn is_settled(&self) -> bool {
        self.disk().is_none_or(|file| file.file().is_settled())
    }

    /// What has come from a server.
    pub fn piece(self) -> Option<Piece> {
        match self.home {
            Home::Disk(_) => None,
            Home::Memory(bytes, _) => Some(bytes),
        }
    }

    pub fn size(&self) -> u64 {
        self.range.end - self.range.start
    }

    /// The place of these bytes in the file.
    pub fn place(&self, range: &Range<u64>) -> Range<u64> {
        self.range.start + range.start..self.range.start + range.end
    }

    pub fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match &self.home {
            Home::Disk(file) => file.read_at(out, self.range.start + at),
            Home::Memory(bytes, _) => {
                let from = usize::try_from(at).ok().and_then(|at| bytes.get().get(at..));
                let from = from.and_then(|rest| rest.get(..out.len()));
                out.copy_from_slice(from.ok_or_else(|| damaged!("a chunk has only {} bytes", self.size()))?);
                Ok(())
            }
        }
    }

    pub fn prepare(&self, range: Range<u64>) {
        if let Home::Disk(file) = &self.home {
            file.prepare(self.place(&range));
        }
    }

    /// See whether what was read of it belongs together, and tell [`steady_by`] if not.
    pub fn check(&self) -> Result<()> {
        self.disk().map_or(Ok(()), |file| file.file().check())
    }
}

/// The number of a place in a grid with so many places along each axis.
fn number(place: impl Iterator<Item = usize>, counts: &[usize]) -> usize {
    place.zip(counts).fold(0, |number, (place, count)| number * count + place)
}

fn open(path: &Path) -> Result<Option<Arc<Disk>>> {
    match Disk::open(path) {
        Ok(file) => Ok(Some(Arc::new(file))),
        Err(Error::Missing(_)) => Ok(None),
        Err(error) => Err(error),
    }
}
