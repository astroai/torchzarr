//! Unpacked blocks that stay for a while.
//!
//! Who trains a network asks for a few rows after the other, often from places all over a chunk, and has to unpack a
//! whole block for each of them. Blosc has blocks of some hundred kilobytes. With other codecs, the only block is the
//! chunk. So blocks that somebody wants a second time stay in memory, together with the version of their file.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed};

use bolide_base::Version;
use bolide_base::memory::Buffer;
use bolide_base::recent::Recent;
use bolide_far::Piece;

use crate::chunk::Chunk;
use crate::part::{self, Runs};

/// So many bytes can stay before the first of them have to be of use.
const CREDIT: isize = 256 << 20;
/// A block that is of use pays for so many others.
const PAYS_FOR: isize = 2;
/// When they are of no use, still one of so many stays, because that can change.
const SOMETIMES: usize = 16;

/// Those of one array.
pub struct Kept {
    /// By the numbers of the chunk and of the block.
    blocks: Recent<(usize, usize), Arc<Block>>,
    /// The bytes of the last block that came here. Most likely all others have as many, because one writer writes them.
    size: AtomicUsize,
    /// To copy a block takes about half as long as to unpack it. If there are many more of them than have room, and
    /// somebody asks for any of them, it goes before it is of use. This counts the bytes that may still stay.
    credit: AtomicIsize,
    tries: AtomicUsize,
    /// Chunks as a server has sent them, by their numbers. They stay when somebody wants a part of one for the first time,
    /// because to get them again takes much longer than to unpack them.
    packed: Recent<usize, (Version, Piece)>,
}

impl Default for Kept {
    fn default() -> Kept {
        Kept {
            blocks: Recent::default(),
            size: AtomicUsize::new(0),
            credit: AtomicIsize::new(CREDIT),
            tries: AtomicUsize::new(0),
            packed: Recent::default(),
        }
    }
}

pub struct Block {
    /// Of the file of its chunk.
    version: Version,
    /// Bytes that a block of this chunk has. The last one can have fewer.
    size: usize,
    bytes: Buffer,
}

/// What a request wants from one chunk, and has already.
#[derive(Default)]
pub struct Found {
    /// The bytes of each of them, apart from the last one of the chunk.
    size: usize,
    /// With their numbers, in order.
    blocks: Vec<(usize, Arc<Block>)>,
    is_all: bool,
}

impl std::fmt::Debug for Kept {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.blocks.memory())
    }
}

impl Kept {
    /// The blocks that are here. `wanted` gives the numbers of all that somebody wants, if they have so many bytes each.
    /// `version` is that of the file, and only asked for if there are any.
    pub fn find(
        &self,
        chunk: usize,
        wanted: impl FnOnce(usize) -> Vec<usize>,
        version: impl FnOnce() -> Option<Version>,
    ) -> Found {
        if self.blocks.is_empty() {
            return Found::default();
        }
        let size = self.size.load(Relaxed);
        let wanted = wanted(size);
        let found = self.blocks.get_each(wanted.iter().map(|&block| (chunk, block)));
        if found.iter().all(Option::is_none) {
            return Found::default();
        }
        let Some(version) = version() else {
            return Found::default();
        };
        let blocks = wanted.iter().zip(found).filter_map(|(&number, block)| {
            let block = block.filter(|block| block.version == version && block.size == size)?;
            Some((number, block))
        });
        let blocks: Vec<_> = blocks.collect();
        let paid = PAYS_FOR * (blocks.len() * size) as isize;
        if self.credit.fetch_add(paid, Relaxed) > CREDIT {
            self.credit.store(CREDIT, Relaxed);
        }
        Found { size, is_all: blocks.len() == wanted.len(), blocks }
    }

    /// Whether to keep a block that had to be unpacked, by the numbers of its chunk and of its own.
    pub fn wants(&self, place: (usize, usize)) -> bool {
        self.blocks.was_seen(place)
            && (self.credit.load(Relaxed) > 0 || self.tries.fetch_add(1, Relaxed).is_multiple_of(SOMETIMES))
    }

    /// Keep a block. All others of the chunk have `size` bytes.
    pub fn keep(&self, chunk: &Chunk, place: (usize, usize), size: usize, bytes: Buffer) -> (usize, Arc<Block>) {
        self.size.store(size, Relaxed);
        let (version, memory) = (chunk.version(), bytes.len());
        self.credit.fetch_sub(memory as isize, Relaxed);
        let block = Arc::new(Block { version, size, bytes });
        self.blocks.keep(place, block.clone(), memory, true);
        (place.1, block)
    }

    /// Whether there is a block of a chunk, by the numbers of both.
    pub fn has(&self, place: (usize, usize)) -> bool {
        self.blocks.memory_of([place]) > 0
    }

    /// A chunk as a server has sent it.
    pub fn packed(&self, chunk: usize, version: Version) -> Option<Piece> {
        self.packed.get(chunk).filter(|(kept, _)| *kept == version).map(|(_, bytes)| bytes)
    }

    /// Keep one of those, unless all of it is here already.
    pub fn keep_packed(&self, chunk: usize, (version, bytes): (Version, Piece), is_one_block: bool) {
        if is_one_block && self.has((chunk, 0)) {
            return self.packed.let_go([chunk]);
        }
        let bytes = bytes.alone();
        let memory = bytes.get().len();
        self.packed.keep(chunk, (version, bytes), memory, true);
    }
}

impl Found {
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    pub fn is_all(&self) -> bool {
        self.is_all
    }

    /// The version of the file that they come from, if there are any.
    pub fn version(&self) -> Option<Version> {
        self.blocks.first().map(|(_, block)| block.version)
    }

    /// The blocks of this chunk have so many bytes. Those of another size are of no use.
    pub fn expect(&mut self, size: usize) {
        if self.size != size {
            *self = Found { size, ..Found::default() };
        }
    }

    pub fn add(&mut self, block: (usize, Arc<Block>)) {
        let at = self.blocks.partition_point(|(number, _)| *number < block.0);
        self.blocks.insert(at, block);
    }

    pub fn block(&self, number: usize) -> Option<&[u8]> {
        let at = self.blocks.binary_search_by_key(&number, |block| block.0).ok()?;
        Some(&self.blocks[at].1.bytes)
    }

    /// Copy parts of a row, which are in the blocks that are here, or else in `chunk`.
    pub fn copy(&self, chunk: &[u8], row: Range<usize>, out: &mut [u8], runs: &Runs) {
        if let Some(row) = self.one_place(chunk, &row) {
            return part::copy([row], row.len(), out, out.len(), runs);
        }
        for (from, to) in &runs.starts {
            let (mut from, mut to, mut left) = (row.start + from, *to, runs.count);
            while left > 0 {
                // Those that are in the same block come together.
                let end = (from / self.size + 1) * self.size;
                let count = end.saturating_sub(from + runs.size).checked_div(runs.near).map_or(1, |n| left.min(n + 1));
                let bytes = from..from + (count - 1) * runs.near + runs.size;
                match self.one_place(chunk, &bytes) {
                    Some(bytes) => part::copy_pieces(bytes, &mut out[to..], runs.size, (count, runs.near, runs.far)),
                    None => self.copy_all(chunk, bytes, &mut out[to..][..runs.size]),
                }
                (from, to, left) = (from + count * runs.near, to + count * runs.far, left - count);
            }
        }
    }

    /// Copy these bytes of the chunk.
    pub fn copy_all(&self, chunk: &[u8], bytes: Range<usize>, out: &mut [u8]) {
        if let Some(bytes) = self.one_place(chunk, &bytes) {
            return out.copy_from_slice(bytes);
        }
        let (mut from, mut rest) = (bytes.start, out);
        while !rest.is_empty() {
            let end = (from / self.size + 1) * self.size;
            let (out, after) = rest.split_at_mut(rest.len().min(end - from));
            if let Some(bytes) = self.one_place(chunk, &(from..from + out.len())) {
                out.copy_from_slice(bytes);
            }
            (from, rest) = (end, after);
        }
    }

    /// These bytes of the chunk, if they are not in several blocks.
    fn one_place<'a>(&'a self, chunk: &'a [u8], bytes: &Range<usize>) -> Option<&'a [u8]> {
        if self.blocks.is_empty() || bytes.is_empty() {
            return Some(&chunk[bytes.clone()]);
        }
        let number = bytes.start / self.size;
        let is_in_one = (bytes.end - 1) / self.size == number;
        is_in_one.then(|| match self.block(number) {
            Some(block) => &block[bytes.start - number * self.size..bytes.end - number * self.size],
            None => &chunk[bytes.clone()],
        })
    }
}
