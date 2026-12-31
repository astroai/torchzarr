//! Where the bytes of a chunk are: in a file of their own, or in a file with many chunks, which Zarr calls a shard.
//!
//! A shard has a table with the place of each chunk, at its start or at its end.

use std::collections::HashMap;
use std::iter;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::file::Bytes;
use bolide_base::lock::Lock;
use bolide_base::recent::Recent;
use bolide_base::steady::{print, steady_by};
use bolide_base::{DType, Error, Result, Source, Version, pool};
use bolide_codecs::Buffer;
use bolide_far::{Part, Piece};
use bolide_gather::{Block, Disk, Encoding, Origin, scatter};
use serde_json::Value;

use crate::ahead::Ahead;
use crate::array::{lengths, list};
use crate::check;
use crate::codec::{Desk, Press};
use crate::codecs::Codecs;
use crate::error::{damaged, unsupported};
use crate::far::Files;
use crate::form::Form;
use crate::kind::Kind;

/// One read keeps at most so many shards open.
const MOST_OPEN: usize = 64;

/// What a description says about chunks in a chunk.
#[derive(Clone, Debug)]
pub struct Sharding {
    /// The shape of the small ones.
    pub chunk: Vec<usize>,
    pub codecs: Codecs,
    /// What has happened to the table before it was written.
    index: Codecs,
    starts_with_table: bool,
    /// The bytes of a value that nobody wrote.
    fill: Vec<u8>,
    /// What each value is, and whether the numbers in it have another order of bytes.
    form: Form,
}

/// How the shards of an array look.
pub struct Shards {
    pub sharding: Sharding,
    /// So many chunks does a shard have along each axis.
    counts: Vec<usize>,
    /// So many shards does the array have along each axis.
    grid: Vec<usize>,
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
pub struct Opened {
    /// By the numbers of the shards.
    shards: Lock<HashMap<usize, Option<Arc<Shard>>>>,
    /// The chunks that it needs from a server.
    pub ahead: Option<Ahead>,
    /// That of the files on a server when this began.
    pub version: Version,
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
    Memory(Piece, PathBuf, Version),
}

const NO_VERSION: Version = Version { device: 0, inode: 0, size: 0, modified_ns: 0, changed_ns: 0 };

/// The bytes that a table has for each chunk.
const PLACE: usize = 16;
/// What it has for chunks that nobody wrote.
const NOBODY: [u64; 2] = [u64::MAX; 2];

impl std::fmt::Debug for Shards {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?} chunks each", self.counts)
    }
}

impl Sharding {
    /// For chunks with so many axes and values of this kind.
    pub fn parse(about: &Value, axes: usize, form: &Form, fill: &[u8]) -> Result<Sharding> {
        let chunk = lengths(about.get("chunk_shape"))?;
        let bytes = chunk.iter().try_fold(fill.len().max(1), |all, &length| all.checked_mul(length));
        if chunk.len() != axes || !bytes.is_some_and(|bytes| (1..=isize::MAX as usize).contains(&bytes)) {
            return Err(damaged!("the chunks of a shard have the shape {chunk:?}"));
        }
        let number = Form::from(Kind::Number(DType::UInt64));
        let index = Codecs::version_3(list(about.get("index_codecs")), 1, &number, &[0; 8])?;
        if !index.is_plain() {
            return Err(unsupported!("the tables of shards are compressed"));
        }
        let starts_with_table = match about.get("index_location").and_then(Value::as_str) {
            Some("start") => true,
            Some("end") | None => false,
            Some(other) => return Err(unsupported!("the tables of shards are at the {other}")),
        };
        let codecs = Codecs::version_3(list(about.get("codecs")), axes, form, fill)?;
        let form = form.clone().with_order(codecs.is_swapped);
        Ok(Sharding { chunk, codecs, index, starts_with_table, fill: fill.to_vec(), form })
    }

    /// How many chunks a shard of this shape has along each axis.
    fn counts(&self, whole: &[usize]) -> Result<Vec<usize>> {
        let is_whole = |(&whole, &chunk): (&usize, &usize)| whole > 0 && whole.is_multiple_of(chunk);
        if whole.len() != self.chunk.len() || !whole.iter().zip(&self.chunk).all(is_whole) {
            return Err(damaged!("chunks of {:?} do not fill shards of {whole:?}", self.chunk));
        }
        let counts: Vec<_> = whole.iter().zip(&self.chunk).map(|(whole, chunk)| whole / chunk).collect();
        let bytes = counts.iter().try_fold(PLACE, |all, &count| all.checked_mul(count));
        match bytes.is_some_and(|bytes| bytes <= isize::MAX as usize) {
            true => Ok(counts),
            false => Err(damaged!("no shard has {counts:?} chunks")),
        }
    }

    /// The bytes of a table with so many chunks.
    fn table_bytes(&self, count: usize) -> usize {
        self.index.stored(PLACE * count)
    }

    fn table(&self, bytes: &[u8]) -> Result<Vec<[u64; 2]>> {
        let number = |bytes| match self.index.is_swapped {
            true => u64::from_ne_bytes(bytes).swap_bytes(),
            false => u64::from_ne_bytes(bytes),
        };
        let numbers = self.index.checked(bytes)?.as_chunks().0.iter().copied().map(number);
        let numbers: Vec<_> = numbers.collect();
        Ok(numbers.as_chunks().0.to_vec())
    }

    /// No file that is right has more bytes than this for a shard with so many bytes of values.
    pub fn most_bytes(&self, bytes: usize) -> usize {
        let chunk = self.chunk.iter().product::<usize>() * self.fill.len().max(1);
        let count = bytes / chunk;
        self.codecs.most_bytes(chunk).saturating_add(PLACE).saturating_mul(count).saturating_add(check::SIZE * 8)
    }

    /// What to copy between each small chunk and a whole one of this shape, into the whole one or out of it.
    fn blocks(&self, whole: &[usize], is_into: bool) -> Result<impl Iterator<Item = Block>> {
        let (counts, chunk) = (self.counts(whole)?, self.chunk.clone());
        let (mut steps, mut inside) = (vec![1; whole.len()], vec![1; whole.len()]);
        for axis in (1..whole.len()).rev() {
            steps[axis - 1] = steps[axis] * whole[axis];
            inside[axis - 1] = inside[axis] * chunk[axis];
        }
        Ok(places(counts).map(move |place| {
            let start = place.iter().zip(&chunk).zip(&steps).map(|((place, chunk), step)| place * chunk * step).sum();
            let mut block = if is_into { Block::run(0, 0, start, 1) } else { Block::run(0, start as u64, 0, 1) };
            for axis in (0..chunk.len()).rev() {
                let (from, to) = if is_into { (inside[axis], steps[axis]) } else { (steps[axis], inside[axis]) };
                block.repeat(chunk[axis], from as u64, to);
            }
            block
        }))
    }

    /// The bytes of each of the `count` chunks in the file of a shard, or nothing for those that nobody wrote.
    pub fn apart<'a>(&self, bytes: &'a [u8], count: usize) -> Result<Vec<Option<&'a [u8]>>> {
        let table_bytes = self.table_bytes(count);
        let table = match self.starts_with_table {
            true => bytes.get(..table_bytes),
            false => bytes.len().checked_sub(table_bytes).and_then(|start| bytes.get(start..)),
        };
        let table = table.ok_or_else(|| damaged!("a shard with {count} chunks has only {} bytes", bytes.len()))?;
        let chunk = |[start, length]: [u64; 2]| {
            if [start, length] == NOBODY {
                return Ok(None);
            }
            let range = start.checked_add(length).map(|end| start as usize..end as usize);
            let chunk = range.and_then(|range| bytes.get(range));
            chunk.map(Some).ok_or_else(|| damaged!("{length} bytes from byte {start} on are not in a shard"))
        };
        self.table(table)?.into_iter().map(chunk).collect()
    }

    /// Take a whole shard of this shape apart, and say how many bytes its values have.
    pub fn decode(&self, bytes: &[u8], whole: &[usize], out: &mut [u8]) -> Result<usize> {
        let size = self.fill.len();
        let chunks = self.apart(bytes, self.counts(whole)?.iter().product())?;
        let mut values = vec![0; self.chunk.iter().product::<usize>() * size];
        for (block, packed) in self.blocks(whole, true)?.zip(chunks) {
            if let Some(packed) = packed {
                let packed = self.codecs.checked(packed)?;
                let found = Desk::with(|desk| self.codecs.decode(desk, packed, &self.chunk, &mut values))?;
                if found != values.len() {
                    return Err(damaged!("a chunk has {found} bytes, and should have {}", values.len()));
                }
                self.form.swap(&mut values);
            } else {
                values.chunks_mut(size).for_each(|value| value.copy_from_slice(&self.fill));
            }
            scatter(&values, 0, &block, Encoding::Plain { size, swapped: None }, out)?;
        }
        Ok(out.len())
    }

    /// Put a whole shard of this shape together, and say how many bytes at the front of `out` it has. Chunks that only
    /// have the value for those that nobody wrote are left out.
    pub fn encode(&self, bytes: &[u8], whole: &[usize], threads: usize, out: &mut Buffer) -> Result<usize> {
        let size = self.fill.len();
        let packed = pool::map_each(self.blocks(whole, false)?.collect(), threads, |block| {
            let mut values = vec![0; self.chunk.iter().product::<usize>() * size];
            scatter(bytes, 0, &block, Encoding::Plain { size, swapped: None }, &mut values)?;
            if values.chunks(size).all(|value| value == self.fill) {
                return Ok(None);
            }
            self.form.swap(&mut values);
            let mut packed = Buffer::default();
            let size = Press::with(|press| self.codecs.encode(press, &values, &self.chunk, &mut packed))?;
            packed.sized(size)?;
            Ok(Some(packed))
        })?;
        let packed: Vec<_> = packed.iter().map(|packed| packed.as_ref().map(Buffer::bytes)).collect();
        self.join(&packed, out)
    }

    /// Put a shard together from its chunks, of which some may have nothing, and say how many bytes it has.
    pub fn join(&self, chunks: &[Option<impl AsRef<[u8]>>], out: &mut Buffer) -> Result<usize> {
        let table_bytes = self.table_bytes(chunks.len());
        let mut at = if self.starts_with_table { table_bytes } else { 0 };
        let (mut table, mut end) = (Vec::with_capacity(PLACE * chunks.len()), at);
        for chunk in chunks {
            let size = chunk.as_ref().map(|chunk| chunk.as_ref().len());
            let place = size.map_or(NOBODY, |size| [end as u64, size as u64]);
            end += size.unwrap_or(0);
            let number = |number: u64| if self.index.is_swapped { number.swap_bytes() } else { number };
            table.extend(place.into_iter().flat_map(|part| number(part).to_ne_bytes()));
        }
        let all = if self.starts_with_table { end } else { end + table_bytes };
        let out = out.sized(all)?;
        for chunk in chunks.iter().flatten().map(AsRef::as_ref) {
            out[at..][..chunk.len()].copy_from_slice(chunk);
            at += chunk.len();
        }
        let mut index = Buffer::default();
        Press::with(|press| self.index.encode(press, &table, &[chunks.len(), 2], &mut index))?;
        let to = if self.starts_with_table { &mut out[..table_bytes] } else { &mut out[end..] };
        to.copy_from_slice(index.bytes());
        Ok(all)
    }
}

impl Shards {
    /// For an array of this shape, with shards of the shape `whole`.
    pub fn new(sharding: Sharding, shape: &[usize], whole: &[usize]) -> Result<Shards> {
        let counts = sharding.counts(whole)?;
        Ok(Shards {
            sharding,
            counts,
            grid: shape.iter().zip(whole).map(|(n, whole)| n.div_ceil(*whole)).collect(),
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
        let start = if self.sharding.starts_with_table { 0 } else { start };
        self.table(&file.read_range(start..start + size)?, file.file().opened())
    }

    fn table_bytes(&self) -> u64 {
        self.sharding.table_bytes(self.counts.iter().product()) as u64
    }

    fn table(&self, bytes: &[u8], version: Version) -> Result<Table> {
        Ok(Table { chunks: self.sharding.table(bytes)?, version })
    }

    /// Where the table is in the file of a shard.
    pub fn place_of_table(&self) -> Part {
        match self.sharding.starts_with_table {
            true => Part::Between(0, self.table_bytes()),
            false => Part::Last(self.table_bytes()),
        }
    }

    /// A shard on a server, if its table is known.
    pub fn known(&self, number: usize, version: Version) -> Option<Shard> {
        let table = self.tables.get(number).filter(|table| table.version == version)?;
        Some(Shard { file: None, table })
    }

    /// A shard on a server that has sent its table.
    pub fn received(&self, number: usize, table: &[u8], version: Version) -> Result<Shard> {
        let table = Arc::new(self.table(table, version)?);
        self.keep(number, &table);
        Ok(Shard { file: None, table })
    }
}

impl Opened {
    /// For a read that begins now. `far` has the files if they are on a server.
    pub fn new(far: Option<&Files>) -> Opened {
        // That of a file on a disk comes with the file.
        let version = far.map_or(NO_VERSION, Files::version);
        Opened { shards: Lock::default(), ahead: None, version }
    }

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

    pub fn from_afar(bytes: Piece, path: PathBuf, version: Version) -> Chunk {
        Chunk { range: 0..bytes.get().len() as u64, home: Home::Memory(bytes, path, version) }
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
            Home::Memory(bytes, ..) => Some(bytes.get()),
        }
    }

    /// The same as something that one can read from, at the places that [`Chunk::place`] gives.
    pub fn origin(&self) -> Arc<dyn Origin> {
        match &self.home {
            Home::Disk(file) => file.clone(),
            Home::Memory(bytes, ..) => Arc::new(Bytes(Arc::new(bytes.clone()))),
        }
    }

    pub fn path(&self) -> &Path {
        match &self.home {
            Home::Disk(file) => file.file().path(),
            Home::Memory(_, path, _) => path,
        }
    }

    pub fn version(&self) -> Version {
        match &self.home {
            Home::Disk(file) => file.file().opened(),
            Home::Memory(.., version) => *version,
        }
    }

    /// Whether no change of its file can go unnoticed. On a server, nobody would notice any.
    pub fn is_settled(&self) -> bool {
        self.disk().is_none_or(|file| file.file().is_settled())
    }

    /// What has come from a server.
    pub fn piece(self) -> Option<Piece> {
        match self.home {
            Home::Disk(_) => None,
            Home::Memory(bytes, ..) => Some(bytes),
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
            Home::Memory(bytes, ..) => {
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

/// All places of a grid, along the last axis first.
pub fn places(grid: Vec<usize>) -> impl Iterator<Item = Vec<usize>> {
    let count = grid.iter().product::<usize>();
    let first = (count > 0).then(|| vec![0; grid.len()]);
    let following = move |place: &Vec<usize>| {
        let mut place = place.clone();
        next(&mut place, &grid);
        Some(place)
    };
    iter::successors(first, following).take(count)
}

/// Go on to the next place of a grid, along the last axis first.
pub fn next(place: &mut [usize], counts: &[usize]) {
    for (place, count) in place.iter_mut().zip(counts).rev() {
        *place += 1;
        if *place < *count {
            return;
        }
        *place = 0;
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
