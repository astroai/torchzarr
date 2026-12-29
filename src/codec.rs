//! What has happened to the bytes of a chunk before they were written.

use std::cell::RefCell;
use std::ops::Range;

use bolide_base::direct::Direct;
use bolide_base::{Result, pool};
use bolide_codecs::{Buffer, Decoder, lz4, unshuffle};
use bolide_gather::{Block, Encoding, each_part, in_order, scatter};
use serde_json::Value;

use crate::chunk::Chunk;
use crate::error::{damaged, unsupported};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Nothing,
    Blosc,
    Zstd,
    Gzip,
    Zlib,
    Bzip2,
    /// A block of LZ4 as numcodecs writes it: behind the number of its bytes once it is unpacked.
    Lz4,
}

/// All that has happened to the values of a chunk before they were written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Codecs {
    pub codec: Codec,
    /// Whether four bytes with a checksum of all others follow at the end.
    has_checksum: bool,
    /// Whether the bytes of every number have another order than here.
    pub is_swapped: bool,
    /// Which axis of the array each axis of the chunk is, if they have another order.
    pub order: Option<Vec<usize>>,
    /// If a filter has sorted the bytes before they were packed, by their places in numbers of so many bytes.
    pub shuffled: Option<usize>,
}

/// Bytes of a checksum.
const CHECKSUM: usize = 4;
/// Files that are longer than this are not read as a whole when only a part of the chunk is needed.
const LONG: u64 = 1 << 20;
/// It takes longer to start threads than to unpack fewer bytes than this.
const FOR_THREADS: usize = 256 << 10;
/// So much of a long file is read first.
const PAGE: u64 = 4096;
/// Bytes of a file that one thread reads at a time.
pub const PART: usize = 1 << 20;

/// How a file holds the values of a chunk.
pub enum Layout {
    /// They are there as they are, from this byte on.
    Plain(u64),
    /// They have to be unpacked, all at once.
    Whole,
    /// Each block can be unpacked on its own.
    Blocks(Blocks),
}

/// The blocks of a chunk of Blosc 1.
pub struct Blocks {
    head: [u8; 16],
    /// How many bytes a block has once it is unpacked. The last one can have fewer.
    pub size: usize,
    /// Where they are in the file.
    ranges: Vec<Range<u64>>,
}

impl Codec {
    fn layout(self, chunk: &Chunk, bytes: Option<&[u8]>, chunk_bytes: usize) -> Result<Layout> {
        let size = bytes.map_or(chunk.size(), |bytes| bytes.len() as u64);
        match self {
            Codec::Nothing if size == chunk_bytes as u64 => return Ok(Layout::Plain(0)),
            Codec::Nothing => {
                return Err(damaged!("a chunk has {size} bytes, and should have {chunk_bytes}"));
            }
            Codec::Blosc if size >= 16 => {}
            _ => return Ok(Layout::Whole),
        }
        let mut front = Vec::new();
        let front = match bytes {
            Some(bytes) => bytes,
            None => {
                // Most often this has the table of the blocks as well.
                front.resize(size.min(PAGE) as usize, 0);
                chunk.read_at(&mut front, 0)?;
                &front
            }
        };
        // Blosc 1 begins with four small numbers and three sizes: of the values, of a block, and of the file.
        let (&head, _) = front.split_first_chunk::<16>().expect("there are 16 bytes");
        let number = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]) as usize;
        let (flags, all, block) = (head[2], number(4), number(8));
        // Both ways to shuffle at the same time are the sign of Blosc 2. What is not right is left to the decoder.
        if flags & 5 == 5 || all != chunk_bytes || !(1..=all).contains(&block) {
            return Ok(Layout::Whole);
        }
        // It keeps values as they are if they would not get shorter, which is what happens to noise.
        if flags & 2 != 0 {
            let is_complete = size >= 16 + all as u64;
            return Ok(if is_complete { Layout::Plain(16) } else { Layout::Whole });
        }
        // Then comes where each block starts. The threads that wrote them did not always do so in order.
        let table_bytes = 4 * all.div_ceil(block);
        if 16 + table_bytes as u64 > size {
            return Ok(Layout::Whole);
        }
        let mut table = vec![0; table_bytes];
        match front.get(16..16 + table_bytes) {
            Some(front) => table.copy_from_slice(front),
            None => chunk.read_at(&mut table, 16)?,
        }
        let starts = table.as_chunks().0.iter().map(|&at| u64::from(u32::from_le_bytes(at)));
        let starts: Vec<_> = starts.collect();
        let mut sorted = starts.clone();
        sorted.sort_unstable();
        let ranges = starts.into_iter().map(|start| {
            let next = sorted.partition_point(|&other| other <= start);
            let end = sorted.get(next).copied().unwrap_or(size).min(size);
            start.min(end)..end
        });
        Ok(Layout::Blocks(Blocks { head, size: block, ranges: ranges.collect() }))
    }

    fn named(name: &str) -> Result<Codec> {
        match name {
            "blosc" => Ok(Codec::Blosc),
            "zstd" => Ok(Codec::Zstd),
            "gzip" => Ok(Codec::Gzip),
            "zlib" => Ok(Codec::Zlib),
            "bz2" => Ok(Codec::Bzip2),
            "lz4" => Ok(Codec::Lz4),
            _ => Err(unknown(name)),
        }
    }

    /// Decode a chunk into the front of `out`, and say how many bytes that are.
    pub fn decode(self, decoder: &mut Decoder, bytes: &[u8], out: &mut [u8]) -> Result<usize> {
        match self {
            Codec::Nothing => {
                let room = out.get_mut(..bytes.len());
                room.ok_or_else(|| damaged!("a chunk is longer than it should be"))?.copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc => decoder.blosc(bytes, out),
            Codec::Zstd => decoder.zstd(bytes, out),
            Codec::Gzip => decoder.gzip(bytes, out),
            Codec::Zlib => decoder.zlib(bytes, out),
            Codec::Bzip2 => decoder.bzip2(bytes, out),
            Codec::Lz4 => {
                let (&size, bytes) =
                    bytes.split_first_chunk().ok_or_else(|| damaged!("a chunk is too short for its size"))?;
                match lz4(bytes, out)? {
                    found if found == u32::from_le_bytes(size) as usize => Ok(found),
                    found => Err(damaged!("a chunk has {found} bytes, and not as many as it says")),
                }
            }
        }
    }
}

impl Codecs {
    /// Those of version 2, for a chunk with so many axes.
    pub fn version_2(
        filters: &[Value],
        compressor: Option<&Value>,
        axes: usize,
        is_reversed: bool,
        is_swapped: bool,
    ) -> Result<Codecs> {
        let shuffled = match filters {
            [] => None,
            [filter] if filter.get("id").and_then(Value::as_str) == Some("shuffle") => Some(element(filter)?),
            _ => return Err(unsupported!("chunks are written with the filters {filters:?}")),
        };
        let codec = match compressor {
            None | Some(Value::Null) => Codec::Nothing,
            Some(compressor) => Codec::named(compressor.get("id").and_then(Value::as_str).unwrap_or_default())?,
        };
        Ok(Codecs {
            codec,
            has_checksum: false,
            is_swapped,
            order: (is_reversed && axes > 1).then(|| (0..axes).rev().collect()),
            shuffled,
        })
    }

    pub fn version_3(list: &[Value], axes: usize) -> Result<Codecs> {
        let mut codecs = Codecs::version_2(&[], None, axes, false, false)?;
        let mut list = list.iter().peekable();
        let mut order: Vec<usize> = (0..axes).collect();
        while let Some(about) = list.next_if(|about| name(about) == "transpose") {
            order = transposed(&order, about.pointer("/configuration/order"))?;
        }
        codecs.order = (!order.is_sorted()).then_some(order);
        match list.next() {
            Some(about) if name(about) == "bytes" => {
                let order = about.pointer("/configuration/endian").and_then(Value::as_str);
                codecs.is_swapped = order.is_some_and(|order| (order == "big") != cfg!(target_endian = "big"));
            }
            Some(about) if name(about) == "vlen-utf8" => {}
            Some(about) => return Err(unknown(name(about))),
            None => return Err(damaged!("nothing says how chunks become bytes")),
        }
        for about in list {
            match name(about) {
                name if codecs.has_checksum => {
                    return Err(unsupported!("chunks are packed with {name} after a checksum"));
                }
                "crc32c" => codecs.has_checksum = true,
                _ if codecs.codec != Codec::Nothing => return Err(unsupported!("chunks are packed twice")),
                "numcodecs.shuffle" if codecs.shuffled.is_none() => {
                    codecs.shuffled = Some(element(about.get("configuration").unwrap_or(&Value::Null))?);
                }
                // The library numcodecs writes the same bytes under names of its own.
                name => codecs.codec = Codec::named(name.strip_prefix("numcodecs.").unwrap_or(name))?,
            }
        }
        Ok(codecs)
    }

    /// Whether to read a chunk as a whole, before anybody looks at how it is stored.
    pub fn wants_whole(&self, chunk: &Chunk) -> bool {
        match self.codec {
            _ if self.has_checksum || self.order.is_some() || self.shuffled.is_some() => true,
            Codec::Nothing => false,
            _ if chunk.bytes().is_some() => true,
            Codec::Blosc => chunk.size() <= LONG,
            _ => true,
        }
    }

    /// The bytes of a chunk that are work for one thread, about, if several can work on the same chunk.
    pub fn part_bytes(&self) -> Option<usize> {
        match self.codec {
            _ if self.order.is_some() || self.shuffled.is_some() => None,
            Codec::Nothing if !self.has_checksum => Some(PART),
            Codec::Blosc => Some(FOR_THREADS),
            _ => None,
        }
    }

    /// Look how a chunk of `chunk_bytes` is stored. All of its bytes may be here already.
    pub fn layout(&self, chunk: &Chunk, bytes: Option<&[u8]>, chunk_bytes: usize) -> Result<Layout> {
        if self.order.is_some() || self.shuffled.is_some() {
            return Ok(Layout::Whole);
        }
        self.codec.layout(chunk, bytes, chunk_bytes)
    }

    /// The bytes without their checksum, if it is right.
    pub fn checked<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8]> {
        if !self.has_checksum {
            return Ok(bytes);
        }
        let (bytes, checksum) =
            bytes.split_last_chunk::<CHECKSUM>().ok_or_else(|| damaged!("a chunk is too short for its checksum"))?;
        if crc32c::crc32c(bytes) != u32::from_le_bytes(*checksum) {
            return Err(damaged!("the checksum of a chunk is wrong"));
        }
        Ok(bytes)
    }

    /// Bytes that take so many in a file, if no codec makes them fewer.
    pub fn stored(&self, bytes: usize) -> usize {
        bytes + if self.has_checksum { CHECKSUM } else { 0 }
    }

    /// Decode a chunk that has this shape and values of `size` bytes, and say how many bytes that are.
    pub fn decode(
        &self,
        desk: &mut Desk,
        bytes: &[u8],
        (shape, size): (&[usize], usize),
        out: &mut [u8],
    ) -> Result<usize> {
        let Some(order) = &self.order else {
            return self.sorted(&mut desk.decoder, &mut desk.shuffled, bytes, out);
        };
        let stored = desk.packed.sized(out.len())?;
        let found = self.sorted(&mut desk.decoder, &mut desk.shuffled, bytes, stored)?;
        // How far the next value along each axis of the array is, as the chunk has them and as they should be.
        let (mut from, mut step) = (vec![0; shape.len()], 1);
        for &axis in order.iter().rev() {
            from[axis] = step;
            step *= shape[axis] as u64;
        }
        let (mut values, mut to) = (Block::run(0, 0, 0, 1), 1);
        for (axis, &length) in shape.iter().enumerate().rev() {
            values.repeat(length, from[axis], to);
            to *= length;
        }
        if found == out.len() {
            scatter(stored, 0, &values, Encoding::Plain { size, swapped: None }, out)?;
        }
        Ok(found)
    }

    /// The same without the order of the axes.
    fn sorted(&self, decoder: &mut Decoder, room: &mut Buffer, bytes: &[u8], out: &mut [u8]) -> Result<usize> {
        let Some(size) = self.shuffled else {
            return self.codec.decode(decoder, bytes, out);
        };
        let shuffled = room.sized(out.len())?;
        let found = self.codec.decode(decoder, bytes, shuffled)?;
        unshuffle(size, &shuffled[..found], out)
    }
}

/// The size of the numbers whose bytes a filter has sorted.
fn element(about: &Value) -> Result<usize> {
    let size = about.get("elementsize").map_or(Some(4), Value::as_u64);
    let size = size.and_then(|size| usize::try_from(size).ok());
    size.ok_or_else(|| damaged!("bytes are sorted for numbers of {:?} bytes", about.get("elementsize")))
}

/// The name of a codec of version 3.
fn name(about: &Value) -> &str {
    about.get("name").and_then(Value::as_str).unwrap_or_default()
}

fn unknown(name: &str) -> bolide_base::Error {
    let name = if name.is_empty() { "something without a name" } else { name };
    unsupported!("chunks are written with {name}, which this version does not read")
}

/// The order of the axes after one more change.
fn transposed(axes: &[usize], order: Option<&Value>) -> Result<Vec<usize>> {
    let number = |value: &Value| value.as_u64().map(|axis| axis as usize);
    let order: Option<Vec<_>> = order.and_then(Value::as_array).and_then(|order| order.iter().map(number).collect());
    let mut sorted = order.clone().unwrap_or_default();
    sorted.sort_unstable();
    match order {
        Some(order) if sorted.iter().copied().eq(0..axes.len()) => Ok(order.iter().map(|&axis| axes[axis]).collect()),
        order => Err(damaged!("the axes of a chunk have the order {order:?}")),
    }
}

impl Blocks {
    /// Unpack some blocks, with their numbers and the memory where each of them goes. `bytes` are those of the whole
    /// chunk, if somebody has them.
    pub fn unpack(
        &self,
        chunk: &Chunk,
        bytes: Option<&[u8]>,
        blocks: Vec<(usize, &mut [u8])>,
        threads: usize,
    ) -> Result<()> {
        if let Some(bytes) = bytes {
            let threads = if blocks.len() * self.size < FOR_THREADS { 1 } else { threads };
            return pool::run_each(blocks, threads, |(i, out)| {
                let range = self.ranges[i].start as usize..self.ranges[i].end as usize;
                Desk::with(|desk| desk.decoder.blosc_block(&self.head, &bytes[range], out))
            });
        }
        let mut blocks = blocks;
        blocks.sort_unstable_by_key(|(i, _)| self.ranges[*i].start);
        let inside: Vec<_> = blocks.iter().map(|(i, _)| self.ranges[*i].clone()).collect();
        let ranges: Vec<_> = inside.iter().map(|range| chunk.place(range)).collect();
        let direct = Direct::new(chunk.place(&(0..chunk.size())));
        if let Some(file) = chunk.disk()
            && let Some(way) = direct.way(file.file().file(), &in_order(ranges.clone()))
        {
            let jobs = blocks.into_iter().zip(&ranges);
            let jobs = jobs.map(|((_, out), range)| (out, vec![range.clone()]));
            return way.read_each(jobs.collect(), threads, |out: &mut [u8], loaded| {
                Desk::with(|desk| desk.decoder.blosc_block(&self.head, loaded[0].bytes(), out))
            });
        }
        // What a thread reads is in its cache when it unpacks it.
        each_part(
            blocks,
            self.size,
            threads,
            |i| chunk.prepare(inside[i].clone()),
            |(i, out)| {
                let range = &self.ranges[i];
                Desk::with(|desk| {
                    let bytes = desk.packed.sized((range.end - range.start) as usize)?;
                    chunk.read_at(bytes, range.start)?;
                    desk.decoder.blosc_block(&self.head, bytes, out)
                })
            },
        )
    }
}

/// Read a whole chunk into `out`.
pub fn fetch(chunk: &Chunk, out: &mut [u8], threads: usize) -> Result<()> {
    let end = out.len() as u64;
    let whole = chunk.place(&(0..end));
    let direct = Direct::new(whole.clone());
    if let Some(file) = chunk.disk()
        && let Some(way) = direct.way_into(file.file().file(), &whole)
    {
        return way.read_into(whole.start, out, threads, |_| {});
    }
    let range = |i: usize| (i * PART) as u64..end.min(((i + 1) * PART) as u64);
    each_part(
        out.chunks_mut(PART).enumerate().collect(),
        PART,
        threads,
        |i| chunk.prepare(range(i)),
        |(i, out)| chunk.read_at(out, range(i).start),
    )
}

/// What a thread needs again for every block or chunk.
#[derive(Default)]
pub struct Desk {
    pub decoder: Decoder,
    /// The bytes of one as its file has them.
    pub packed: Buffer,
    /// The same, unpacked, if a filter has sorted them.
    shuffled: Buffer,
}

/// The same for a chunk whose blocks may be done by others: its file, and what was in it.
#[derive(Default)]
pub struct Room {
    pub packed: Buffer,
    pub unpacked: Buffer,
}

/// More memory than this goes back when a thread is done.
pub const MOST_KEPT: usize = 1 << 26;

impl Desk {
    /// Do something with the desk of this thread.
    pub fn with<T>(work: impl FnOnce(&mut Desk) -> T) -> T {
        thread_local! {
            static DESK: RefCell<Desk> = RefCell::default();
        }
        DESK.with_borrow_mut(|desk| {
            let result = work(desk);
            desk.decoder.shrink(MOST_KEPT);
            desk.packed.shrink(MOST_KEPT);
            desk.shuffled.shrink(MOST_KEPT);
            result
        })
    }
}

impl Room {
    /// Do something with so many rooms of this thread.
    pub fn with<T>(count: usize, work: impl FnOnce(&mut [Room]) -> T) -> T {
        thread_local! {
            static ROOMS: RefCell<Vec<Room>> = RefCell::default();
        }
        ROOMS.with_borrow_mut(|rooms| {
            if rooms.len() < count {
                rooms.resize_with(count, Room::default);
            }
            let result = work(&mut rooms[..count]);
            // All rooms together keep no more than that of each kind.
            let mut left = [MOST_KEPT; 2];
            for Room { packed, unpacked } in rooms {
                for (memory, left) in [packed, unpacked].into_iter().zip(&mut left) {
                    memory.shrink(*left);
                    *left -= memory.capacity();
                }
            }
            result
        })
    }
}
