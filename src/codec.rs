//! What makes the bytes of a chunk fewer.

use std::cell::RefCell;
use std::io::{Read, Write};
use std::num::NonZeroU64;
use std::ops::Range;

use bolide_base::direct::Direct;
use bolide_base::{DType, Error, Result, pool};
use bolide_codecs::zfp::Zfp;
use bolide_codecs::{Blosc, BloscCodec, Buffer, Decoder, Encoder, Sort, lz4};
use bolide_gather::{each_part, in_order};
use libdeflater::{CompressionLvl, Compressor};
use lzma_rust2::{CheckType, LzmaOptions, LzmaReader, LzmaWriter, XzOptions, XzReader, XzWriter};
use pco::data_types::NumberType;
use pco::standalone::{FileDecompressor, simple_compress, simple_decompress_into};
use pco::{ChunkConfig, DeltaSpec, ModeSpec, PagingSpec};
use serde_json::Value;

use crate::chunk::Chunk;
use crate::error::{argument, damaged, unsupported};
use crate::numbers::{Number, Numbers};

/// What packs the bytes, and with which settings somebody else should do it again.
#[derive(Clone, Debug, PartialEq)]
pub enum Codec {
    Nothing,
    /// The settings stay as they are written, because nobody needs them to read.
    Blosc(Value, usize),
    Zstd(Value),
    Gzip(Value),
    Zlib(Value),
    Bzip2(Value),
    /// A block of LZ4 as numcodecs writes it: behind the number of its bytes once it is unpacked.
    Lz4,
    Lzma(Value),
    /// Numbers of this type, which pcodec packs together.
    Pco(Value, Option<Numbers>),
    /// A stream of zfp with its own head.
    Zfp,
}

/// It takes longer to start threads than to unpack fewer bytes than this.
const FOR_THREADS: usize = 256 << 10;
/// So much of a long file is read first.
const PAGE: u64 = 4096;
/// Bytes of a file that one thread reads at a time.
pub const PART: usize = 1 << 20;
/// Kilobytes that a file of LZMA can ask for. The largest that its own program has is a sixteenth of this.
const LZMA_MEMORY: u32 = 1 << 20;
/// Bytes before the first block of zfp.
const ZFP_HEAD: usize = 12;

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
    /// Look how a chunk of `chunk_bytes` is stored. All of its bytes may be here already.
    pub fn layout(&self, chunk: &Chunk, bytes: Option<&[u8]>, chunk_bytes: usize) -> Result<Layout> {
        let size = bytes.map_or(chunk.size(), |bytes| bytes.len() as u64);
        match self {
            Codec::Nothing if size == chunk_bytes as u64 => return Ok(Layout::Plain(0)),
            Codec::Nothing => {
                return Err(damaged!("a chunk has {size} bytes, and should have {chunk_bytes}"));
            }
            Codec::Blosc(..) if size >= 16 => {}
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

    /// One of the library numcodecs, or of Zarr 3, if there is one with this name. It packs numbers of this type, or
    /// other values of so many bytes.
    pub fn named(name: &str, about: &Value, size: usize, numbers: Option<Numbers>) -> Option<Codec> {
        let about = about.clone();
        Some(match name {
            "blosc" => Codec::Blosc(about, size),
            "zstd" => Codec::Zstd(about),
            "gzip" => Codec::Gzip(about),
            "zlib" => Codec::Zlib(about),
            "bz2" => Codec::Bzip2(about),
            "lz4" => Codec::Lz4,
            "lzma" => Codec::Lzma(about),
            "pcodec" => Codec::Pco(about, numbers),
            "zfpy" => Codec::Zfp,
            _ => return None,
        })
    }

    /// Whether it takes the numbers themselves, and not their bytes. Zarr 3 makes a difference between the two.
    pub fn takes_numbers(&self) -> bool {
        matches!(self, Codec::Pco(..) | Codec::Zfp)
    }

    /// Decode a chunk into the front of `out`, and say how many bytes that are.
    pub fn decode(&self, decoder: &mut Decoder, bytes: &[u8], out: &mut [u8]) -> Result<usize> {
        match self {
            Codec::Nothing => {
                let room = out.get_mut(..bytes.len());
                room.ok_or_else(|| damaged!("a chunk is longer than it should be"))?.copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc(..) => decoder.blosc(bytes, out),
            Codec::Zstd(_) => decoder.zstd(bytes, out),
            Codec::Gzip(_) => decoder.gzip(bytes, out),
            Codec::Zlib(_) => decoder.zlib(bytes, out),
            Codec::Bzip2(_) => decoder.bzip2(bytes, out),
            Codec::Lz4 => {
                let (&size, bytes) =
                    bytes.split_first_chunk().ok_or_else(|| damaged!("a chunk is too short for its size"))?;
                match lz4(bytes, out)? {
                    found if found == u32::from_le_bytes(size) as usize => Ok(found),
                    found => Err(damaged!("a chunk has {found} bytes, and not as many as it says")),
                }
            }
            Codec::Lzma(about) => match about.get("format").map_or(Some(1), Value::as_u64) {
                Some(0..=2) if bytes.starts_with(b"\xfd7zXZ\0") => {
                    all_of(XzReader::new_mem_limit(bytes, true, LZMA_MEMORY), out)
                }
                Some(0..=2) => {
                    all_of(LzmaReader::new_mem_limit(bytes, LZMA_MEMORY, None).map_err(|error| lzma(&error))?, out)
                }
                _ => Err(unsupported!("chunks are written with LZMA, but without its head")),
            },
            Codec::Pco(..) => unpack_pco(bytes, out),
            Codec::Zfp => match bytes.split_at_checked(ZFP_HEAD) {
                // The last 12 bits are not all the same, unless more follow them.
                Some((head, bytes)) if head[10] >> 4 != 0xf || head[11] != 0xff => Zfp::parse(head)?.unpack(bytes, out),
                Some(_) => Err(unsupported!("zfp left out what no single number says")),
                None => Err(damaged!("a chunk is too short for zfp")),
            },
        }
    }

    /// Pack bytes into the front of `out`, and say how many these are.
    pub fn encode(&self, press: &mut Press, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        // A setting that is not there, or null, has the usual value.
        let number = |about: &Value, key: &str, usual: i64| match about.get(key) {
            None | Some(Value::Null) => Ok(usual),
            Some(number) => number.as_i64().ok_or_else(|| argument!("a codec has the {key} {number}")),
        };
        let level = |about: &Value, usual: i64, most: i64| {
            let level = number(about, "level", usual)?;
            let level = if level < 0 { usual } else { level };
            if level > most {
                return Err(argument!("a codec has the level {level}, and the highest is {most}"));
            }
            Ok(level)
        };
        match self {
            Codec::Nothing => {
                out.sized(bytes.len())?.copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Codec::Blosc(about, size) => {
                let size = number(about, "typesize", *size as i64)?.max(1) as usize;
                let codec = match about.get("cname").and_then(Value::as_str) {
                    // They only differ in how long the packer looks.
                    Some("lz4" | "lz4hc") | None => BloscCodec::Lz4,
                    Some("blosclz") => BloscCodec::BloscLz,
                    Some("snappy") => BloscCodec::Snappy,
                    Some("zlib") => BloscCodec::Zlib,
                    Some("zstd") => BloscCodec::Zstd,
                    Some(other) => return Err(argument!("blosc has no codec {other}")),
                };
                let usual = Value::from("shuffle");
                let shuffle = about.get("shuffle").unwrap_or(&usual);
                let sort = match (shuffle.as_str(), shuffle.as_i64()) {
                    (Some("noshuffle"), _) | (_, Some(0)) => Sort::Nothing,
                    (Some("shuffle"), _) | (_, Some(1)) => Sort::Bytes,
                    (Some("bitshuffle"), _) | (_, Some(2)) => Sort::Bits,
                    // This is what numcodecs takes, if it has the choice.
                    (_, Some(-1)) => {
                        if size == 1 {
                            Sort::Bits
                        } else {
                            Sort::Bytes
                        }
                    }
                    _ => return Err(argument!("blosc cannot shuffle by {shuffle}")),
                };
                let level = u8::try_from(number(about, "clevel", 5)?).ok().filter(|level| *level <= 9);
                let level = level.ok_or_else(|| argument!("the levels of blosc go from 0 to 9"))?;
                press.encoder.blosc(&Blosc { codec, level, sort, size }, bytes, out)
            }
            Codec::Zstd(about) => {
                let level = i32::try_from(number(about, "level", 0)?).unwrap_or(i32::MAX);
                press.encoder.zstd(level, bytes, out)
            }
            Codec::Gzip(about) => {
                let level = level(about, 1, 9)? as u8;
                let gzip = match &mut press.gzip {
                    Some((known, gzip)) if *known == level => gzip,
                    other => {
                        let level_of_gzip = CompressionLvl::new(level.into()).unwrap_or_default();
                        &mut other.insert((level, Compressor::new(level_of_gzip))).1
                    }
                };
                let most = gzip.gzip_compress_bound(bytes.len());
                let packed = gzip.gzip_compress(bytes, out.sized(most)?);
                packed.map_err(|error| Error::Internal(format!("gzip failed: {error}")))
            }
            Codec::Zlib(about) => press.encoder.zlib(level(about, 6, 9)? as u8, bytes, out),
            Codec::Bzip2(about) => press.encoder.bzip2(level(about, 1, 9)? as u32, bytes, out),
            Codec::Lz4 => {
                let size = u32::try_from(bytes.len()).map_err(|_| argument!("a chunk of LZ4 has at most 4 GB"))?;
                let packed = press.encoder.lz4_block(bytes, &mut press.room)?;
                let out = out.sized(4 + packed)?;
                out[..4].copy_from_slice(&size.to_le_bytes());
                out[4..].copy_from_slice(&press.room.bytes()[..packed]);
                Ok(out.len())
            }
            Codec::Lzma(about) => {
                let packed = pack_lzma(about, number(about, "preset", 6)?, bytes)?;
                out.sized(packed.len())?.copy_from_slice(&packed);
                Ok(packed.len())
            }
            Codec::Pco(about, numbers) => {
                let order = number(about, "delta_encoding_order", 1)? as usize;
                let numbers = numbers.ok_or_else(|| argument!("pcodec only packs numbers"))?;
                let config = ChunkConfig::default()
                    .with_compression_level(level(about, 8, 12)? as usize)
                    .with_mode_spec(match about.get("mode_spec").and_then(Value::as_str) {
                        Some("classic") => ModeSpec::Classic,
                        _ => ModeSpec::Auto,
                    })
                    .with_delta_spec(match about.get("delta_spec").and_then(Value::as_str) {
                        Some("no_op" | "none") => DeltaSpec::NoOp,
                        Some("try_lookback") => DeltaSpec::TryLookback,
                        Some("try_consecutive") => DeltaSpec::TryConsecutive(order),
                        _ if about.get("delta_encoding_order").is_some_and(Value::is_u64) => {
                            DeltaSpec::TryConsecutive(order)
                        }
                        _ => DeltaSpec::Auto,
                    })
                    .with_paging_spec(PagingSpec::EqualPagesUpTo(
                        number(about, "equal_pages_up_to", pco::DEFAULT_MAX_PAGE_N as i64)?.max(1) as usize,
                    ))
                    .with_enable_8_bit(true);
                let packed = pack_pco(numbers, bytes, &config)?;
                out.sized(packed.len())?.copy_from_slice(&packed);
                Ok(packed.len())
            }
            Codec::Zfp => Err(unsupported!("this version does not write zfp")),
        }
    }
}

/// Read all that is there into the front of `out`.
fn all_of(mut packed: impl Read, out: &mut [u8]) -> Result<usize> {
    let mut found = 0;
    loop {
        let read = match &mut out[found..] {
            // There may be nothing else, but its checksum comes last.
            [] => match packed.read(&mut [0]).map_err(|error| lzma(&error))? {
                0 => return Ok(found),
                _ => return Err(damaged!("a chunk is longer than it should be")),
            },
            rest => packed.read(rest).map_err(|error| lzma(&error))?,
        };
        if read == 0 {
            return Ok(found);
        }
        found += read;
    }
}

fn lzma(error: &std::io::Error) -> Error {
    damaged!("lzma cannot unpack a chunk: {error}")
}

fn pack_lzma(about: &Value, preset: i64, bytes: &[u8]) -> Result<Vec<u8>> {
    if about.get("filters").is_some_and(|filters| !filters.is_null()) {
        return Err(unsupported!("this version does not write LZMA with filters"));
    }
    // The highest bit stands for one that takes longer.
    let preset = (preset & 0x7fff_ffff) as u32;
    if preset > 9 {
        return Err(argument!("the levels of LZMA go from 0 to 9"));
    }
    let failed = |error: std::io::Error| Error::Internal(format!("lzma failed: {error}"));
    match about.get("format").map_or(Some(1), Value::as_u64) {
        Some(1) => {
            let mut options = XzOptions::with_preset(preset);
            options.set_check_sum_type(match about.get("check").and_then(Value::as_i64) {
                None | Some(-1 | 4) => CheckType::Crc64,
                Some(0) => CheckType::None,
                Some(1) => CheckType::Crc32,
                Some(10) => CheckType::Sha256,
                Some(other) => return Err(argument!("LZMA has no checksum {other}")),
            });
            options.set_block_size(None::<NonZeroU64>);
            let mut packed = XzWriter::new(Vec::new(), options).map_err(failed)?;
            packed.write_all(bytes).map_err(failed)?;
            packed.finish().map_err(failed)
        }
        Some(2) => {
            let options = LzmaOptions::with_preset(preset);
            let size = Some(bytes.len() as u64);
            let mut packed = LzmaWriter::new_use_header(Vec::new(), &options, size).map_err(failed)?;
            packed.write_all(bytes).map_err(failed)?;
            packed.finish().map_err(failed)
        }
        _ => Err(unsupported!("this version does not write LZMA without its head")),
    }
}

/// Do something with the type of Rust for a type of numbers of pcodec.
macro_rules! with_number_of_pco {
    ($dtype:expr, $number:ident => $body:expr, $other:expr) => {{
        macro_rules! with {
            ($rust:ty) => {{
                type $number = $rust;
                $body
            }};
        }
        match $dtype {
            DType::UInt8 => with!(u8),
            DType::Int8 => with!(i8),
            DType::UInt16 => with!(u16),
            DType::Int16 => with!(i16),
            DType::UInt32 => with!(u32),
            DType::Int32 => with!(i32),
            DType::UInt64 => with!(u64),
            DType::Int64 => with!(i64),
            DType::Float16 => with!(half::f16),
            DType::Float32 => with!(f32),
            DType::Float64 => with!(f64),
            _ => $other,
        }
    }};
}

/// Unpack numbers of pcodec, in the order of bytes of this machine. The file says which type they have.
fn unpack_pco(bytes: &[u8], out: &mut [u8]) -> Result<usize> {
    let failed = |error: pco::errors::PcoError| damaged!("pcodec cannot unpack a chunk: {error}");
    let (file, rest) = FileDecompressor::new(bytes).map_err(failed)?;
    let dtype = match file.peek_number_type_or_termination(rest).map_err(failed)? {
        None => return Ok(0),
        Some(NumberType::U8) => DType::UInt8,
        Some(NumberType::I8) => DType::Int8,
        Some(NumberType::U16) => DType::UInt16,
        Some(NumberType::I16) => DType::Int16,
        Some(NumberType::U32) => DType::UInt32,
        Some(NumberType::I32) => DType::Int32,
        Some(NumberType::U64) => DType::UInt64,
        Some(NumberType::I64) => DType::Int64,
        Some(NumberType::F16) => DType::Float16,
        Some(NumberType::F32) => DType::Float32,
        Some(NumberType::F64) => DType::Float64,
        Some(other) => return Err(unsupported!("pcodec has numbers of the type {other:?}")),
    };
    with_number_of_pco!(dtype, T => {
        let mut numbers = vec![T::default(); out.len() / dtype.size()];
        let progress = simple_decompress_into(bytes, &mut numbers).map_err(failed)?;
        if !progress.finished {
            return Err(damaged!("a chunk is longer than it should be"));
        }
        T::put(numbers[..progress.n_processed].iter().copied(), Numbers::here(dtype).is_big, out);
        Ok(progress.n_processed * dtype.size())
    }, Err(unsupported!("pcodec has no {}", dtype.name())))
}

fn pack_pco(numbers: Numbers, bytes: &[u8], config: &ChunkConfig) -> Result<Vec<u8>> {
    let dtype = numbers.dtype;
    let packed = with_number_of_pco!(dtype, T => {
        simple_compress(&T::each(bytes, numbers.is_big).collect::<Vec<_>>(), config)
    }, return Err(argument!("pcodec does not pack {}", dtype.name())));
    packed.map_err(|error| argument!("pcodec cannot pack a chunk: {error}"))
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
    /// What it is on the way from there to its values.
    pub between: [Buffer; 2],
}

/// The same for a thread that packs chunks.
#[derive(Default)]
pub struct Press {
    encoder: Encoder,
    gzip: Option<(u8, Compressor)>,
    room: Buffer,
    /// What a chunk is on the way from its values to its file.
    pub between: [Buffer; 2],
    /// The values of a chunk, and the bytes of its file.
    pub values: Buffer,
    pub file: Buffer,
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
        DESK.with(|desk| {
            // Chunks in a chunk are decoded while somebody is at the desk.
            let Ok(mut desk) = desk.try_borrow_mut() else { return work(&mut Desk::default()) };
            let result = work(&mut desk);
            desk.decoder.shrink(MOST_KEPT);
            desk.packed.shrink(MOST_KEPT);
            desk.between.iter_mut().for_each(|room| room.shrink(MOST_KEPT));
            result
        })
    }
}

impl Press {
    /// Do something with the press of this thread.
    pub fn with<T>(work: impl FnOnce(&mut Press) -> T) -> T {
        thread_local! {
            static PRESS: RefCell<Press> = RefCell::default();
        }
        PRESS.with(|press| {
            let Ok(mut press) = press.try_borrow_mut() else { return work(&mut Press::default()) };
            let result = work(&mut press);
            let Press { room, between: [near, far], values, file, .. } = &mut *press;
            [room, near, far, values, file].into_iter().for_each(|room| room.shrink(MOST_KEPT));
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
