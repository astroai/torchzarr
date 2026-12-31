//! What a read wants from a chunk, and where that goes.

use std::iter;
use std::mem::take;
use std::ops::Range;

use bolide_base::steady::print;
use bolide_base::{Result, Version, memory, pool};
use bolide_codecs::Buffer;

use crate::chunk::Chunk;
use crate::codec::Blocks;
use crate::error::damaged;
use crate::kept::{Found, Kept};
use crate::read::Span;

/// Rows are copied together until the result has so many bytes of them, from one chunk after the other. So all that fills the
/// same bytes of the cache comes at the same time.
const TOGETHER: usize = 1 << 14;
/// It takes longer to start threads than to copy fewer bytes than this.
const FOR_THREADS: usize = 1 << 18;
/// Values from up to so many chunks are copied together, for example those of all polarizations. See [`Strip::copy`].
pub const MOST: usize = 4;

/// The same bytes of every row, in pieces of the same size.
#[derive(Clone, Debug, PartialEq)]
pub struct Runs {
    /// Where some pieces are in the chunk, and where they go in the result.
    pub starts: Vec<(usize, usize)>,
    pub size: usize,
    /// Each of them is the first of so many, with a fixed way from one to the next in the chunk and in the result.
    pub count: usize,
    pub near: usize,
    pub far: usize,
}

impl Runs {
    /// A single piece.
    pub fn one(from: usize, to: usize, size: usize) -> Runs {
        Runs { starts: vec![(from, to)], size, count: 1, near: 0, far: 0 }
    }

    /// Whether there is one piece of so many bytes.
    pub fn is_one(&self, size: usize) -> bool {
        self.starts.len() * self.count == 1 && self.size == size
    }

    pub fn bytes(&self) -> usize {
        self.starts.len() * self.count * self.size
    }

    /// Nothing in the chunk is in front of these bytes or behind them.
    pub fn range(&self) -> Range<usize> {
        match (self.starts.first(), self.starts.last(), self.count) {
            (Some((first, _)), Some((last, _)), 1..) => *first..last + (self.count - 1) * self.near + self.size,
            _ => 0..0,
        }
    }

    /// Where each piece is, and where it goes.
    pub fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        let one = |i: usize, (from, to): (usize, usize)| (from + i * self.near, to + i * self.far);
        self.starts.iter().flat_map(move |&start| (0..self.count).map(move |i| one(i, start)))
    }
}

/// Goes through rows of a chunk, with some of them at a time.
#[derive(Clone)]
pub struct Cursor<'a> {
    rows: &'a [Range<usize>],
    /// Of the first range.
    done: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(rows: &'a [Range<usize>]) -> Cursor<'a> {
        Cursor { rows, done: 0 }
    }

    /// The next rows that follow each other in the chunk, but no more than `most`. There are none at the end.
    fn next(&mut self, most: usize) -> Range<usize> {
        let Some((first, rest)) = self.rows.split_first() else {
            return 0..0;
        };
        let start = first.start + self.done;
        let end = first.end.min(start.saturating_add(most));
        (self.rows, self.done) = match end == first.end {
            true => (rest, 0),
            false => (self.rows, end - first.start),
        };
        start..end
    }

    fn skip(&mut self, mut count: usize) {
        while count > 0 && !self.rows.is_empty() {
            count -= self.next(count).len();
        }
    }

    /// The next `count` rows, or all that are left.
    pub fn take(&mut self, mut count: usize) -> Vec<Range<usize>> {
        let some = iter::from_fn(|| {
            let rows = self.next(count);
            count -= rows.len();
            (!rows.is_empty()).then_some(rows)
        });
        some.collect()
    }
}

/// Rows that follow each other in the result.
struct Strip<'a> {
    /// They are the next ones here.
    rows: Cursor<'a>,
    out: &'a mut [u8],
}

impl Strip<'_> {
    /// Copy from one chunk, or from several with values that are next to each other in the result.
    fn copy(&mut self, sources: &[Source], row_bytes: usize) {
        let mut cursor = self.rows.clone();
        let mut rest = &mut *self.out;
        while !rest.is_empty() {
            let rows = cursor.next(rest.len() / row_bytes);
            let (out, after) = rest.split_at_mut(rows.len() * row_bytes);
            Strip::copy_near(rows, out, sources, row_bytes);
            rest = after;
        }
    }

    /// The same for rows that follow each other in the chunk too.
    fn copy_near(rows: Range<usize>, out: &mut [u8], sources: &[Source], row_bytes: usize) {
        let first = &sources[0];
        let runs = first.runs();
        let near = first.part.wanted.row_bytes;
        let (bytes, step) = match first.values {
            Values::Placed => return,
            // A row can be a single number, so these go together.
            Values::Same { run, .. } if first.part.takes_all => return repeat(run, out),
            Values::Same { run, .. } => (0..run.len(), 0),
            Values::Here(found) if first.part.takes_all => {
                return found.copy_all(first.chunk, rows.start * near..rows.end * near, out);
            }
            Values::Here(found) if found.is_empty() => (rows.start * near..rows.end * near, near),
            Values::Here(found) => {
                for (row, out) in rows.clone().zip(out.chunks_mut(row_bytes)) {
                    found.copy(first.chunk, row * near..(row + 1) * near, out, runs);
                }
                return;
            }
        };
        let from = |i: usize| &sources[i].bytes()[bytes.clone()];
        match sources.len() {
            4 => copy([from(0), from(1), from(2), from(3)], step, out, row_bytes, runs),
            3 => copy([from(0), from(1), from(2)], step, out, row_bytes, runs),
            2 => copy([from(0), from(1)], step, out, row_bytes, runs),
            _ => copy([from(0)], step, out, row_bytes, runs),
        }
    }
}

/// The memory for some rows of a chunk.
pub struct Target<'a, 'b> {
    /// The rows, in the order of the result.
    pub rows: &'a [Range<usize>],
    /// Every one of these is for one or several of them.
    pub outs: &'a mut [&'b mut [u8]],
    /// Of each row.
    pub row_bytes: usize,
}

impl Target<'_, '_> {
    /// Give every row its values from these chunks.
    pub fn copy(&mut self, sources: &[Source], threads: usize) -> Result<()> {
        let is_here = |source: &&Source| !matches!(source.values, Values::Placed);
        let sources: Vec<_> = sources.iter().filter(is_here).copied().collect();
        if sources.is_empty() {
            return Ok(());
        }
        let (mut together, mut rest) = (Vec::new(), &*sources);
        while let [first, ..] = rest {
            let is_next = |&n: &usize| rest.get(n).is_some_and(|next| next.is_behind(first, n));
            let (some, after) = rest.split_at(1 + (1..MOST).take_while(is_next).count());
            together.push(some);
            rest = after;
        }
        let row_bytes = self.row_bytes;
        self.each(threads, |strips| {
            for sources in &together {
                strips.iter_mut().for_each(|strip| strip.copy(sources, row_bytes));
            }
        })
    }

    /// Give `place` all rows, some of them at a time.
    fn each(&mut self, threads: usize, place: impl Fn(&mut [Strip]) + Sync) -> Result<()> {
        let bytes = self.outs.iter().map(|out| out.len()).sum::<usize>();
        let most = (TOGETHER / self.row_bytes).max(1);
        let mut cursor = Cursor::new(self.rows);
        let (mut blocks, mut block, mut room) = (Vec::new(), Vec::new(), most);
        for out in &mut *self.outs {
            let mut rest = &mut **out;
            while !rest.is_empty() {
                let count = room.min(rest.len() / self.row_bytes);
                room -= count;
                let (out, after) = rest.split_at_mut(count * self.row_bytes);
                rest = after;
                block.push(Strip { rows: cursor.clone(), out });
                cursor.skip(count);
                if room == 0 {
                    blocks.push(take(&mut block));
                    room = most;
                }
            }
        }
        blocks.push(block);
        let threads = if bytes < FOR_THREADS { 1 } else { threads };
        pool::run_each(blocks, threads, |mut block| {
            place(&mut block);
            Ok(())
        })
    }
}

/// What a request wants from a chunk.
pub struct Wanted<'a> {
    /// Some rows, in order, and each of them once.
    pub rows: &'a [Range<usize>],
    pub row_bytes: usize,
    /// Of each row, nothing in front of these bytes or behind them.
    pub part: Range<usize>,
}

impl Wanted<'_> {
    /// What it needs from the first row that ends behind this byte.
    fn next(&self, byte: usize) -> Option<Range<usize>> {
        let first = byte.checked_sub(self.part.end).map_or(0, |byte| byte / self.row_bytes + 1);
        let rows = self.rows.get(self.rows.partition_point(|rows| rows.end <= first))?;
        let row = rows.start.max(first) * self.row_bytes;
        Some(row + self.part.start..row + self.part.end)
    }

    /// The numbers of the blocks that it needs, if each of them has so many bytes.
    fn blocks(&self, size: usize) -> Vec<usize> {
        let (mut blocks, mut next) = (Vec::new(), 0);
        while let Some(bytes) = self.next(next * size) {
            blocks.extend(next.max(bytes.start / size)..bytes.end.div_ceil(size));
            next = bytes.end.div_ceil(size);
        }
        blocks
    }
}

/// What somebody wants from one chunk.
pub struct Part<'a> {
    pub kept: &'a Kept,
    /// Where the chunk is, along each axis of the array.
    pub place: Vec<usize>,
    pub number: usize,
    /// What the whole read wants, along each axis behind the rows.
    pub section: &'a [Span],
    /// The bytes of the whole chunk.
    pub chunk_bytes: usize,
    pub wanted: Wanted<'a>,
    /// How many bytes that are, without those between them.
    pub bytes: usize,
    pub runs: Runs,
    /// Whether the rows of the result are the rows of the chunk as they are.
    pub takes_all: bool,
}

/// What has come from a chunk.
pub enum Values {
    /// Everything is where it belongs.
    Placed,
    /// Nobody wrote this chunk, so all of its values are the same, and here are those of one run. A row of the chunk can
    /// be much longer than the array.
    Same { run: Vec<u8>, runs: Runs },
    /// They are in these blocks, or else in the memory for the chunk.
    Here(Found),
}

/// A chunk that was read.
#[derive(Clone, Copy)]
pub struct Source<'a> {
    pub part: &'a Part<'a>,
    pub values: &'a Values,
    /// The memory for the chunk.
    pub chunk: &'a [u8],
}

impl Source<'_> {
    /// The values, if all of them are in one place. If they are the same, these are only those of one run.
    fn bytes(&self) -> &[u8] {
        match self.values {
            Values::Same { run, .. } => run,
            _ => self.chunk,
        }
    }

    /// Where each row has its values in [`Source::bytes`], and where they go.
    fn runs(&self) -> &Runs {
        match self.values {
            Values::Same { runs, .. } => runs,
            _ => &self.part.runs,
        }
    }

    /// Whether its values are the ones in the result that come `n` values behind those of the first one.
    fn is_behind(&self, first: &Source, n: usize) -> bool {
        let is_alike = match (first.values, self.values) {
            (Values::Same { .. }, Values::Same { .. }) => true,
            (Values::Here(first), Values::Here(found)) => first.is_empty() && found.is_empty(),
            _ => false,
        };
        let (mine, runs) = (self.runs(), first.runs());
        let starts = runs.starts.iter().map(|(from, to)| (*from, to + n * runs.size));
        let is_regular = |runs: &Runs| (runs.size, runs.count, runs.near, runs.far);
        is_alike && is_regular(mine) == is_regular(runs) && mine.starts.iter().copied().eq(starts)
    }
}

/// What several parts of the same chunk want together.
pub struct Union {
    rows: Vec<Range<usize>>,
    /// Of each row, nothing in front of these bytes or behind them.
    part: Range<usize>,
    bytes: usize,
}

/// Look for that. The parts are not empty.
pub fn union(parts: &[Part]) -> Union {
    let first = parts.iter().map(|part| part.wanted.part.start).min().unwrap_or(0);
    let last = parts.iter().map(|part| part.wanted.part.end).max().unwrap_or(0);
    let mut rows: Vec<_> = parts.iter().flat_map(|part| part.wanted.rows).cloned().collect();
    join(&mut rows);
    Union { rows, part: first..last, bytes: parts.iter().map(|part| part.bytes).sum() }
}

/// Put ranges in order, and make one of those that overlap or follow each other.
pub fn join(rows: &mut Vec<Range<usize>>) {
    rows.sort_unstable_by_key(|rows| rows.start);
    rows.dedup_by(|next, last| {
        let is_near = next.start <= last.end;
        last.end = if is_near { last.end.max(next.end) } else { last.end };
        is_near
    });
}

impl Union {
    /// A part that wants all of this from the chunk of `one`.
    pub fn part<'a>(&'a self, one: &Part<'a>) -> Part<'a> {
        let Range { start, end } = self.part;
        Part {
            place: one.place.clone(),
            wanted: Wanted { rows: &self.rows, row_bytes: one.wanted.row_bytes, part: start..end },
            runs: Runs::one(start, 0, end - start),
            takes_all: false,
            bytes: self.bytes,
            ..*one
        }
    }
}

impl Part<'_> {
    /// What is here already.
    pub fn find(&self, version: impl FnOnce() -> Option<Version>) -> Found {
        self.kept.find(self.number, |size| self.wanted.blocks(size), version)
    }

    /// The values of a chunk that nobody wrote.
    pub fn same(&self, value: &[u8]) -> Values {
        let starts = self.runs.starts.iter().map(|(_, to)| (0, *to)).collect();
        let runs = Runs { starts, near: 0, ..self.runs };
        Values::Same { run: value.repeat(runs.size / value.len()), runs }
    }

    /// The memory for the result, if that takes the chunk as it is.
    fn whole<'c>(&self, target: Option<&'c mut Target>) -> Option<&'c mut [u8]> {
        let target = target?;
        let is_whole = self.takes_all && matches!(target.rows, [rows] if rows.start == 0);
        let [out] = &mut *target.outs else { return None };
        (is_whole && out.len() == self.chunk_bytes).then_some(&mut **out)
    }

    /// A number for what is here now of this chunk.
    pub fn print(&self, values: &Values, chunk: &[u8], target: Option<&Target>) -> u64 {
        let found = match values {
            Values::Placed => return print(&target.map(|target| &*target.outs)),
            Values::Same { run, .. } => return print(run),
            Values::Here(found) => found,
        };
        let Wanted { rows, row_bytes, part } = &self.wanted;
        let mut values = Vec::new();
        let mut add = |bytes: Range<usize>| {
            let (start, size) = (values.len(), bytes.len());
            values.resize(start + size, 0);
            found.copy_all(chunk, bytes, &mut values[start..]);
        };
        match self.takes_all {
            true => rows.iter().for_each(|rows| add(rows.start * row_bytes..rows.end * row_bytes)),
            false => rows.iter().cloned().flatten().for_each(|row| {
                add(row * row_bytes + part.start..row * row_bytes + part.end);
            }),
        }
        print(&values)
    }

    /// Whether what is unpacked now can stay for the next one who wants something from it. That is not so if most of it
    /// is wanted now, or if the file is so young that another change could go unnoticed.
    fn can_stay(&self, bytes: usize, chunk: &Chunk) -> bool {
        self.is_small(bytes) && chunk.is_settled()
    }

    /// Whether less than half of so many bytes is wanted.
    pub fn is_small(&self, bytes: usize) -> bool {
        2 * self.bytes < bytes
    }

    /// Unpack the blocks that are wanted and not `found`.
    pub fn read_blocks(
        &self,
        packed: &Chunk,
        bytes: Option<&[u8]>,
        blocks: &Blocks,
        mut found: Found,
        (target, chunk): (Option<&mut Target>, &mut Buffer),
        threads: usize,
    ) -> Result<Values> {
        let size = blocks.size;
        if let Some(out) = self.whole(target) {
            blocks.unpack(packed, bytes, out.chunks_mut(size).enumerate().collect(), threads)?;
            return Ok(Values::Placed);
        }
        found.expect(size);
        let mut missing = self.wanted.blocks(size);
        missing.retain(|&block| found.block(block).is_none());
        let can_stay = self.can_stay(missing.len() * size, packed);
        // Some get memory of their own, so that they can stay there.
        let (staying, others): (Vec<_>, Vec<_>) =
            missing.into_iter().partition(|&block| can_stay && self.kept.wants((self.number, block)));
        let mut staying = staying
            .into_iter()
            .map(|block| {
                let bytes = size.min(self.chunk_bytes - block * size);
                Ok((block, memory::Buffer::new(bytes)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let chunk = chunk.sized(if others.is_empty() { 0 } else { self.chunk_bytes })?;
        let mut others = others.into_iter().peekable();
        let to_chunk = chunk.chunks_mut(size).enumerate();
        let to_chunk = to_chunk.filter(|(i, _)| others.next_if_eq(i).is_some());
        let to_stay = staying.iter_mut().map(|(block, out)| (*block, &mut **out));
        blocks.unpack(packed, bytes, to_stay.chain(to_chunk).collect(), threads)?;
        for (block, bytes) in staying {
            let block = self.kept.keep(packed, (self.number, block), size, bytes);
            found.add(block);
        }
        Ok(Values::Here(found))
    }

    /// Unpack a chunk that is one block, or that nobody knows how to divide.
    pub fn read_whole(
        &self,
        packed: &Chunk,
        unpack: impl Fn(&mut [u8]) -> Result<usize>,
        (target, chunk): (Option<&mut Target>, &mut Buffer),
    ) -> Result<Values> {
        let size = self.chunk_bytes;
        let unpack = |out: &mut [u8]| match unpack(out)? {
            found if found == size => Ok(()),
            found => Err(damaged!("a chunk has {found} bytes, and should have {size}")),
        };
        if let Some(out) = self.whole(target) {
            unpack(out)?;
            return Ok(Values::Placed);
        }
        let mut found = Found::default();
        if self.can_stay(size, packed) && self.kept.wants((self.number, 0)) {
            let mut bytes = memory::Buffer::new(size)?;
            unpack(&mut bytes)?;
            found.expect(size);
            found.add(self.kept.keep(packed, (self.number, 0), size, bytes));
        } else {
            unpack(chunk.sized(size)?)?;
        }
        Ok(Values::Here(found))
    }
}

/// Fill all of this with the same bytes, again and again.
fn repeat(bytes: &[u8], out: &mut [u8]) {
    if let [byte] = bytes {
        return out.fill(*byte);
    }
    let mut done = bytes.len().min(out.len());
    out[..done].copy_from_slice(&bytes[..done]);
    while 0 < done && done < out.len() {
        let more = done.min(out.len() - done);
        out.copy_within(..more, done);
        done += more;
    }
}

/// Do something with the size of a piece as a constant, or `else` if that is not the one of a few values.
macro_rules! with_size {
    ($size:expr, $n:ident => $done:expr, $else:expr) => {
        with_size!(@ $size, $n => $done, $else, 1 2 4 8 16)
    };
    (@ $size:expr, $n:ident => $done:expr, $else:expr, $($known:literal)*) => {
        match $size {
            $($known => {
                const $n: usize = $known;
                $done
            })*
            _ => $else,
        }
    };
}

/// Copy these runs of every row, from several chunks with runs that follow each other in the result. A row has `near` bytes in
/// a chunk, or none if all rows are the same, and `far` in the result.
pub fn copy<const M: usize>(from: [&[u8]; M], near: usize, out: &mut [u8], far: usize, runs: &Runs) {
    with_size!(runs.size, N => copy_sized::<N, M>(from, near, out, far, runs), {
        for (row, out) in out.chunks_mut(far).enumerate() {
            for (start, to) in runs.iter() {
                for (from, out) in from.iter().zip(out[to..].chunks_mut(runs.size)) {
                    out.copy_from_slice(&from[row * near + start..][..runs.size]);
                }
            }
        }
    });
}

fn copy_sized<const N: usize, const M: usize>(from: [&[u8]; M], near: usize, out: &mut [u8], far: usize, runs: &Runs) {
    let (rows, pieces) = ((out.len() / far, near, far), (runs.count, runs.near, runs.far));
    // It is quicker to go through many at once.
    let (few, many) = if rows.0 < pieces.0 { (rows, pieces) } else { (pieces, rows) };
    for (start, to) in &runs.starts {
        for i in 0..few.0 {
            let (start, out) = (start + i * few.1, &mut out[to + i * few.2..]);
            if M == 1 {
                copy_line::<N>(&from[0][start..], out, many);
                continue;
            }
            for j in 0..many.0 {
                let start = start + j * many.1;
                let out = &mut out[j * many.2..][..N * M];
                for (from, out) in from.iter().zip(out.as_chunks_mut::<N>().0) {
                    out.copy_from_slice(&from[start..][..N]);
                }
            }
        }
    }
}

/// Copy pieces of `size` bytes: so many of them, with so many bytes from one to the next in `from` and in `out`.
pub fn copy_pieces(from: &[u8], out: &mut [u8], size: usize, (count, near, far): (usize, usize, usize)) {
    with_size!(size, N => copy_line::<N>(from, out, (count, near, far)), {
        for i in 0..count {
            out[i * far..][..size].copy_from_slice(&from[i * near..][..size]);
        }
    });
}

fn copy_line<const N: usize>(from: &[u8], out: &mut [u8], (count, near, far): (usize, usize, usize)) {
    if count < 2 || near == 0 {
        (0..count).for_each(|i| out[i * far..][..N].copy_from_slice(&from[..N]));
    } else if far == N {
        let out = &mut out.as_chunks_mut::<N>().0[..count];
        // For short steps, the compiler makes instructions that take many pieces at once.
        let done = match near / N {
            2 if near == 2 * N => copy_steps::<N, 2>(from, out),
            3 if near == 3 * N => copy_steps::<N, 3>(from, out),
            4 if near == 4 * N => copy_steps::<N, 4>(from, out),
            _ => 0,
        };
        let from = from[done * near..].chunks(near);
        out[done..].iter_mut().zip(from).for_each(|(out, from)| out.copy_from_slice(&from[..N]));
    } else {
        let out = out.chunks_mut(far).take(count);
        out.zip(from.chunks(near)).for_each(|(out, from)| out[..N].copy_from_slice(&from[..N]));
    }
}

/// Copy the first of every `STEP` pieces, and say how many that were. Nothing may follow the last one, which is left then.
fn copy_steps<const N: usize, const STEP: usize>(from: &[u8], out: &mut [[u8; N]]) -> usize {
    let from = from.as_chunks::<N>().0.as_chunks::<STEP>().0;
    out.iter_mut().zip(from).for_each(|(out, from)| *out = from[0]);
    from.len().min(out.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_that_somebody_wants() {
        let mut seed = 1_u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        for _ in 0..2000 {
            let (row_bytes, size) = (1 + below(40), 1 + below(60));
            let mut rows: Vec<_> = (0..1 + below(6)).map(|_| below(30)).collect();
            rows.sort_unstable();
            rows.dedup();
            let start = below(row_bytes);
            let strips = rows.chunk_by(|a, b| a + 1 == *b);
            let wanted = Wanted {
                rows: &strips.map(|rows| rows[0]..rows[0] + rows.len()).collect::<Vec<_>>(),
                row_bytes,
                part: start..start + 1 + below(row_bytes - start),
            };
            let is_wanted =
                |byte: usize| rows.contains(&(byte / row_bytes)) && wanted.part.contains(&(byte % row_bytes));
            let block = |i: usize| i * size..((i + 1) * size).min(30 * row_bytes);
            let has: Vec<_> = (0..(30 * row_bytes).div_ceil(size))
                .filter(|&i| {
                    let next = wanted.next(block(i).start);
                    next.is_some_and(|next| next.start < block(i).end)
                })
                .collect();
            assert!(has.iter().all(|&i| block(i).any(is_wanted)));
            assert_eq!(wanted.blocks(size), has);
        }
    }

    #[test]
    fn pieces_go_where_they_belong() {
        let from: Vec<u8> = (0..=255).cycle().take(4000).collect();
        for size in [1, 2, 3, 4, 8, 16] {
            for (step, count) in (1..=5).flat_map(|step| [0, 1, 2, 7, 40].map(|count| (step, count))) {
                for far in [size, size + 3] {
                    // Nothing follows the last piece.
                    let end = if count == 0 { 0 } else { (count - 1) * step * size + size };
                    let mut out = vec![0; count * far];
                    copy_pieces(&from[..end], &mut out, size, (count, step * size, far));
                    let mut wanted = vec![0; count * far];
                    for i in 0..count {
                        wanted[i * far..][..size].copy_from_slice(&from[i * step * size..][..size]);
                    }
                    assert_eq!(out, wanted, "{count} pieces of {size}, one of {step}, {far}");
                }
            }
        }
    }
}
