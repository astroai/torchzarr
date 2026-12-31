//! Writes values into the chunks of an array.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;
use std::{fs, io};

use bolide_base::changing::{self, Changing};
use bolide_base::publish::Draft;
use bolide_base::{Error, Result, pool};
use bolide_codecs::Buffer;

use crate::array::LONGEST_TEXT;
use crate::chunk::{Opened, Shards, places};
use crate::codec::Press;
use crate::error::{argument, unsupported};
use crate::{Array, Span};

/// So long does a change of a file wait for another one.
pub const PATIENCE: Duration = Duration::from_secs(60);
/// It takes longer to start threads than to pack fewer bytes than this.
const FOR_THREADS: usize = 1 << 17;
/// The end of the names of files that are not complete yet.
const DRAFT: &str = ".part";
/// The table of a shard with more chunks than this has a GiB.
const MOST_IN_SHARD: usize = 1 << 26;

/// Where values go along an axis: to some places with the same step between them, or to any others.
#[derive(Clone, Debug)]
pub enum Along {
    Span(Span),
    List(Vec<u64>),
}

/// Places that follow each other in the values and in a chunk: the first one in each, and how many they are.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Run {
    from: usize,
    to: usize,
    count: usize,
}

/// What one chunk gets along an axis.
#[derive(Debug)]
struct Slab {
    chunk: usize,
    runs: Vec<Run>,
    /// Whether nothing of what it had along this axis is left.
    is_covered: bool,
}

/// What one chunk gets.
struct Piece<'a> {
    place: Vec<usize>,
    slabs: Vec<&'a Slab>,
}

impl Along {
    /// Everything on an axis of this length.
    pub fn all(length: usize) -> Along {
        Along::Span(Span::first(length))
    }

    fn count(&self) -> usize {
        match self {
            Along::Span(span) => span.count,
            Along::List(places) => places.len(),
        }
    }

    /// Share it out among chunks of the length `chunk`, on an axis with the length `length`.
    fn slabs(&self, chunk: usize, length: usize) -> Result<Vec<Slab>> {
        let mut slabs = BTreeMap::<usize, Vec<Run>>::new();
        let mut add = |from: usize, place: usize, count: usize| {
            let (chunk, to) = (place / chunk, place % chunk);
            let runs = slabs.entry(chunk).or_default();
            match runs.last_mut() {
                Some(last) if last.from + last.count == from && last.to + last.count == to => last.count += count,
                _ => runs.push(Run { from, to, count }),
            }
        };
        let outside = |place: &dyn std::fmt::Display| argument!("{place} is not inside of an axis of {length}");
        match self {
            Along::Span(span) if span.step == 1 => {
                if span.start.checked_add(span.count).is_none_or(|end| end > length) {
                    return Err(outside(&format!("{span:?}")));
                }
                let (mut place, end) = (span.start, span.start + span.count);
                while place < end {
                    let count = (chunk - place % chunk).min(end - place);
                    add(place - span.start, place, count);
                    place += count;
                }
            }
            Along::Span(span) => {
                let last = span.count.saturating_sub(1).checked_mul(span.step);
                let last = last.and_then(|last| last.checked_add(span.start));
                if span.step == 0 || span.count > 0 && last.is_none_or(|last| last >= length) {
                    return Err(outside(&format!("{span:?}")));
                }
                (0..span.count).for_each(|i| add(i, span.start + i * span.step, 1));
            }
            Along::List(places) => {
                for (i, &place) in places.iter().enumerate() {
                    let place = usize::try_from(place).ok().filter(|&place| place < length);
                    add(i, place.ok_or_else(|| outside(&places[i]))?, 1);
                }
            }
        }
        let slab = |(number, runs): (usize, Vec<Run>)| {
            let most = chunk.min(length - number * chunk);
            Slab { chunk: number, is_covered: is_covered(&runs, most), runs }
        };
        Ok(slabs.into_iter().map(slab).collect())
    }
}

/// Whether these runs reach every one of the first `length` places.
fn is_covered(runs: &[Run], length: usize) -> bool {
    let mut ranges: Vec<_> = runs.iter().map(|run| run.to..run.to + run.count).collect();
    ranges.sort_unstable_by_key(|range| range.start);
    let end = ranges.into_iter().try_fold(0, |end, range| (range.start <= end).then_some(end.max(range.end)));
    end.is_some_and(|end| end >= length)
}

impl Piece<'_> {
    fn is_covered(&self) -> bool {
        self.slabs.iter().all(|slab| slab.is_covered)
    }

    /// Where the values for all of the chunk are, if they follow each other as they do there. All values have the shape
    /// `values`.
    fn direct(&self, values: &[usize], chunk: &[usize]) -> Option<usize> {
        let (mut from, mut step, mut is_whole) = (0, 1, true);
        for (axis, slab) in self.slabs.iter().enumerate().rev() {
            let [run] = &*slab.runs else { return None };
            // In front of an axis with gaps, there can only be a single place.
            if run.count != chunk[axis] || !is_whole && run.count > 1 {
                return None;
            }
            is_whole &= run.count == values[axis];
            from += run.from * step;
            step *= values[axis];
        }
        Some(from)
    }

    /// Call `copy` with the first of some values that follow each other, among all of them and in the chunk, and how many
    /// they are.
    fn each(&self, values: &[usize], chunk: &[usize], mut copy: impl FnMut(usize, usize, usize)) {
        if self.slabs.iter().any(|slab| slab.runs.is_empty()) {
            return;
        }
        let (mut near, mut far) = (1, 1);
        // What the chunk gets along each axis, and the steps there, from the last one on. Axes that it takes as they are
        // belong to the one before.
        let mut axes: Vec<(&[Run], usize, usize)> = Vec::new();
        for (axis, slab) in self.slabs.iter().enumerate().rev() {
            let is_whole = matches!(&*slab.runs, [run] if run.count == values[axis] && run.count == chunk[axis]);
            if !axes.is_empty() || !is_whole {
                axes.push((&slab.runs, near, far));
            }
            near *= values[axis];
            far *= chunk[axis];
        }
        let Some((&(inner, step, _), outer)) = axes.split_first() else { return copy(0, 0, near) };
        // A place on each of the others: the number of a run, and a place in it.
        let mut places = vec![(0, 0); outer.len()];
        loop {
            let (mut from, mut to) = (0, 0);
            for (&(runs, near, far), &(run, i)) in outer.iter().zip(&places) {
                from += (runs[run].from + i) * near;
                to += (runs[run].to + i) * far;
            }
            for run in inner {
                copy(from + run.from * step, to + run.to * step, run.count * step);
            }
            let has_next = outer.iter().zip(&mut places).any(|(&(runs, ..), (run, i))| {
                *i += 1;
                if *i == runs[*run].count {
                    (*run, *i) = (*run + 1, 0);
                }
                let is_inside = *run < runs.len();
                *run = if is_inside { *run } else { 0 };
                is_inside
            });
            if !has_next {
                return;
            }
        }
    }
}

/// The values of a write.
enum Values<'a> {
    /// In the order of bytes of this computer.
    Bytes(&'a [u8]),
    AnyLength(&'a [Vec<u8>]),
}

impl Array {
    /// Write values, which come in the order of bytes of this computer, to these places of every axis. Chunks that hold
    /// nothing but the value for those that nobody wrote have no file.
    ///
    /// Every file is replaced as a whole. If somebody else changes other values of the same file at the same time, one of
    /// the two waits, so that nothing gets lost.
    pub fn write(&self, places: &[Along], values: &[u8], threads: usize) -> Result<()> {
        self.write_values(places, Values::Bytes(values), threads).map_err(|error| error.at(self.path().display()))
    }

    /// The same for text or bytes of any length.
    pub fn write_any_length(&self, places: &[Along], values: &[Vec<u8>], threads: usize) -> Result<()> {
        self.write_values(places, Values::AnyLength(values), threads).map_err(|error| error.at(self.path().display()))
    }

    fn write_values(&self, places: &[Along], values: Values, threads: usize) -> Result<()> {
        let shape: Vec<_> = places.iter().map(Along::count).collect();
        let (found, size, bytes) = match &values {
            Values::Bytes(bytes) => (bytes.len(), self.size()?, bytes.len()),
            Values::AnyLength(values) if self.form.kind.is_any_length() => {
                (values.len(), 1, values.iter().map(|value| 4 + value.len()).sum())
            }
            Values::AnyLength(_) => return Err(argument!("values of any length are not for this array")),
        };
        let wanted = shape.iter().try_fold(size, |all, &count| all.checked_mul(count));
        if shape.len() != self.shape.len() || wanted != Some(found) {
            return Err(argument!("{found} bytes or texts are no values for {shape:?} places of {:?}", self.shape));
        }
        let axes = places.iter().zip(&self.chunks).zip(&self.shape);
        let slabs = axes.map(|((along, &chunk), &length)| along.slabs(chunk, length)).collect::<Result<Vec<_>>>()?;
        let threads = if bytes < FOR_THREADS { 1 } else { threads.min(pool::available()).max(1) };
        Write { array: self, shape, values, fill: self.native_fill() }.all(&slabs, threads)
    }

    /// Take away what chunks have behind the ends of the array, for somebody who makes it longer again.
    pub(crate) fn trim(&self, threads: usize) -> Result<()> {
        let values = if self.form.kind.is_any_length() { Values::AnyLength(&[]) } else { Values::Bytes(&[]) };
        let write = Write { array: self, shape: vec![0; self.shape.len()], values, fill: self.native_fill() };
        let files = self.shards().unwrap_or_else(|| self.chunks.clone());
        for axis in (0..self.shape.len()).filter(|&axis| !self.shape[axis].is_multiple_of(files[axis])) {
            let slabs = self.shape.iter().zip(&self.chunks).enumerate().map(|(other, (&length, &chunk))| {
                let last = length.div_ceil(chunk);
                let chunks = if other == axis { last - 1..last } else { 0..last };
                chunks.map(|chunk| Slab { chunk, runs: Vec::new(), is_covered: other != axis }).collect()
            });
            write.all(&slabs.collect::<Vec<_>>(), threads)?;
        }
        Ok(())
    }
}

/// One call of [`Array::write`].
struct Write<'a> {
    array: &'a Array,
    /// How many values there are along each axis.
    shape: Vec<usize>,
    values: Values<'a>,
    /// The bytes of a value that nobody wrote, in the order of this computer.
    fill: Vec<u8>,
}

impl Write<'_> {
    /// Change all chunks that have a slab on every axis.
    fn all(&self, slabs: &[Vec<Slab>], threads: usize) -> Result<()> {
        let array = self.array;
        if array.is_far() {
            return Err(unsupported!("this version does not write to servers"));
        }
        if array.stored != array.form.size().unwrap_or(1) {
            return Err(unsupported!("a field of records is written together with the others"));
        }
        if array.form.bits.is_some() {
            return Err(unsupported!("this version does not write integers with less than a byte"));
        }
        array.codecs.check_writable()?;
        // The slabs that belong to the same file.
        let counts = array.shards.as_ref().map_or(vec![1; slabs.len()], |shards| shards.counts().to_vec());
        let files = slabs.iter().zip(&counts).map(|(slabs, count)| {
            let is_same = |a: &Slab, b: &Slab| a.chunk / count == b.chunk / count;
            slabs.chunk_by(is_same).collect::<Vec<_>>()
        });
        let files: Vec<_> = files.collect();
        let count = files.iter().map(Vec::len).product::<usize>();
        // The threads share the files, or else the chunks of each.
        let (threads, inside) = if count < threads && array.shards.is_some() { (1, threads) } else { (threads, 1) };
        pool::try_run(count, threads, |mut number| {
            let mut slabs = vec![&[][..]; files.len()];
            for (slabs, files) in slabs.iter_mut().zip(&files).rev() {
                *slabs = files[number % files.len()];
                number /= files.len();
            }
            let pieces = places(slabs.iter().map(|slabs| slabs.len()).collect()).map(|place| {
                let slabs: Vec<_> = place.iter().zip(&slabs).map(|(&i, slabs)| &slabs[i]).collect();
                Piece { place: slabs.iter().map(|slab| slab.chunk).collect(), slabs }
            });
            self.file(&pieces.collect::<Vec<_>>(), inside)
        })
    }

    /// Change the file with these chunks, which is one of them if there are no shards.
    fn file(&self, pieces: &[Piece], threads: usize) -> Result<()> {
        let array = self.array;
        let path = array.path_of(&pieces[0].place);
        loop {
            // Nobody else may change it between now and the end. That is so for new values of all places too: whoever has
            // read the old ones would put them back.
            let held = hold(&path)?;
            let publish = |bytes: Option<&[u8]>| match bytes {
                Some(bytes) => publish(&path, bytes, held.is_some()),
                None if held.is_some() => remove(&path),
                None => Ok(true),
            };
            let is_done = match &array.shards {
                None => Press::with(|press| {
                    let has_values = self.pack(&pieces[0], held.is_some(), press)?;
                    publish(has_values.then(|| press.file.bytes()))
                }),
                Some(shards) => {
                    let mut shard = Buffer::default();
                    let has_values = self.shard(shards, pieces, held.is_some(), threads, &mut shard)?;
                    publish(has_values.then(|| shard.bytes()))
                }
            };
            // If somebody has made the file meanwhile, its other values have to stay.
            if is_done? {
                return Ok(());
            }
        }
    }

    /// Put a shard together from the chunks that change and those that stay as they are. It has nothing if this is false.
    fn shard(
        &self,
        shards: &Shards,
        pieces: &[Piece],
        is_there: bool,
        threads: usize,
        out: &mut Buffer,
    ) -> Result<bool> {
        let array = self.array;
        let (place, _) = shards.split(&pieces[0].place);
        let count = shards.counts().iter().product::<usize>();
        if count > MOST_IN_SHARD {
            return Err(argument!("{count} chunks are too many for one shard. Smaller shards help"));
        }
        let mut chunks: Vec<Option<Vec<u8>>> = vec![None; count];
        if is_there {
            let opened = Opened::default();
            let mut staying = vec![true; chunks.len()];
            pieces.iter().for_each(|piece| staying[shards.split(&piece.place).1] = false);
            for (inside, i) in places(shards.counts().to_vec()).zip(0..).filter(|(_, i)| staying[*i]) {
                let place = place.iter().zip(shards.counts()).zip(inside);
                let place: Vec<_> = place.map(|((place, count), inside)| place * count + inside).collect();
                // What is behind the ends of the array is of no use.
                if place.iter().zip(array.grid()).all(|(place, count)| *place < count)
                    && let Some(chunk) = array.chunk(&place, &opened)?
                {
                    let mut bytes = vec![0; chunk.size() as usize];
                    chunk.read_at(&mut bytes, 0)?;
                    chunk.check()?;
                    chunks[i] = Some(bytes);
                }
            }
        }
        let packed = pool::map_each(pieces.iter().collect(), threads, |piece: &Piece| {
            Press::with(|press| {
                let has_values = self.pack(piece, is_there, press)?;
                Ok::<_, Error>(has_values.then(|| press.file.bytes().to_vec()))
            })
        })?;
        for (piece, packed) in pieces.iter().zip(packed) {
            chunks[shards.split(&piece.place).1] = packed;
        }
        shards.sharding.join(&chunks, out)?;
        Ok(chunks.iter().any(Option::is_some))
    }

    /// Make the bytes that a chunk has in its file, in the memory of the press for that. If all values are the one of
    /// chunks that nobody wrote, there are none, and this is false.
    fn pack(&self, piece: &Piece, is_there: bool, press: &mut Press) -> Result<bool> {
        let array = self.array;
        let count = array.chunks.iter().product::<usize>();
        let is_there = is_there && !piece.is_covered();
        let bytes = match self.values {
            Values::Bytes(bytes) => bytes,
            Values::AnyLength(values) => {
                let old = match is_there {
                    true => array.read_chunk_of_text(&piece.place, &Opened::default())?.unwrap_or_default(),
                    false => Vec::new(),
                };
                // Each one takes at least the four bytes of its length.
                if count > LONGEST_TEXT / 4 {
                    return Err(argument!("a chunk of {count} texts is too much. Smaller chunks help"));
                }
                let mut chunk = vec![&*self.fill; count];
                let is_inside = |place: &[usize]| {
                    let axes = place.iter().zip(&piece.place).zip(&array.chunks).zip(&array.shape);
                    axes.into_iter().all(|(((inside, place), chunk), length)| place * chunk + inside < *length)
                };
                for ((value, old), place) in chunk.iter_mut().zip(&old).zip(places(array.chunks.clone())) {
                    *value = if is_inside(&place) { old } else { value };
                }
                piece.each(&self.shape, &array.chunks, |from, to, count| {
                    let values = values[from..from + count].iter().map(|value| &**value);
                    chunk[to..to + count].iter_mut().zip(values).for_each(|(out, value)| *out = value);
                });
                let has_values = chunk.iter().any(|value| *value != self.fill);
                return if has_values { self.encode(&bytes_of(&chunk)?, press) } else { Ok(false) };
            }
        };
        let size = array.stored;
        let direct = piece.direct(&self.shape, &array.chunks).filter(|_| !array.form.has_swapped());
        if let Some(from) = direct {
            let chunk = &bytes[from * size..][..count * size];
            return if is_same(chunk, &self.fill) { Ok(false) } else { self.encode(chunk, press) };
        }
        let mut room = std::mem::take(&mut press.values);
        let chunk = room.sized(count * size)?;
        // Of a chunk at the end of an axis, a part is behind that.
        let spans = piece.place.iter().zip(&array.chunks).zip(&array.shape).map(|((place, &chunk), length)| {
            let start = place * chunk;
            Span { start, count: chunk.min(length - start), step: 1 }
        });
        let spans: Vec<_> = spans.collect();
        let inside: Vec<_> = spans.iter().map(|span| span.count).collect();
        let is_whole = inside == array.chunks;
        if !is_whole || !is_there && !piece.is_covered() {
            chunk.chunks_exact_mut(size).for_each(|value| value.copy_from_slice(&self.fill));
        }
        if is_there && is_whole {
            array.read(&spans, chunk, 1)?;
        } else if is_there {
            let mut old = vec![0; inside.iter().product::<usize>() * size];
            array.read(&spans, &mut old, 1)?;
            let slabs = inside.iter().map(|&count| Slab {
                chunk: 0,
                runs: vec![Run { from: 0, to: 0, count }],
                is_covered: true,
            });
            let slabs: Vec<_> = slabs.collect();
            let all = Piece { place: Vec::new(), slabs: slabs.iter().collect() };
            all.each(&inside, &array.chunks, |from, to, count| {
                chunk[to * size..][..count * size].copy_from_slice(&old[from * size..][..count * size]);
            });
        }
        piece.each(&self.shape, &array.chunks, |from, to, count| {
            chunk[to * size..][..count * size].copy_from_slice(&bytes[from * size..][..count * size]);
        });
        let has_values = !is_same(chunk, &self.fill);
        if has_values {
            array.form.swap(chunk);
            self.encode(chunk, press)?;
        }
        press.values = room;
        Ok(has_values)
    }

    fn encode(&self, chunk: &[u8], press: &mut Press) -> Result<bool> {
        let mut file = std::mem::take(&mut press.file);
        let size = self.array.codecs.encode(press, chunk, &self.array.chunks, &mut file)?;
        file.sized(size)?;
        press.file = file;
        Ok(true)
    }
}

/// Whether these bytes are the same value again and again.
fn is_same(bytes: &[u8], value: &[u8]) -> bool {
    bytes.starts_with(value) && bytes[value.len()..] == bytes[..bytes.len() - value.len()]
}

/// How many values of any length there are, and then each with its length.
fn bytes_of(values: &[&[u8]]) -> Result<Vec<u8>> {
    let number = |number: usize| {
        let number = u32::try_from(number).map_err(|_| argument!("a chunk of text has a number like {number}"));
        number.map(u32::to_le_bytes)
    };
    let mut bytes = number(values.len())?.to_vec();
    for value in values {
        bytes.extend(number(value.len())?);
        bytes.extend(*value);
    }
    match bytes.len() > LONGEST_TEXT {
        true => Err(argument!("a chunk has {} bytes of text, which is too much. Smaller chunks help", bytes.len())),
        false => Ok(bytes),
    }
}

/// Keep others from changing a file, if there is one.
pub fn hold(path: &Path) -> Result<Option<Changing>> {
    match changing::hold(path, PATIENCE) {
        Ok(held) => Ok(Some(held)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(Error::io(path, &error)),
    }
}

/// Give a file these bytes in one step. If it is there already and may not be replaced, this is false.
pub fn publish(path: &Path, bytes: &[u8], replaces: bool) -> Result<bool> {
    let publish = || {
        let begin = || Draft::at_once(path, replaces, DRAFT);
        let (mut draft, file) = match (begin(), path.parent()) {
            (Err(error), Some(folder)) if error.kind() == io::ErrorKind::NotFound => {
                fs::create_dir_all(folder)?;
                begin()?
            }
            (begun, _) => begun?,
        };
        draft.fill(&file, bytes)?;
        draft.publish(file, false)
    };
    match publish() {
        Ok(()) => Ok(true),
        Err(error) if !replaces && error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(Error::io(path, &error)),
    }
}

/// Remove a file if it is there.
pub fn remove(path: &Path) -> Result<bool> {
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(Error::io(path, &error)),
        _ => Ok(true),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Copies one value at a time what [`Piece::each`] should copy together.
    #[test]
    fn values_get_to_their_places() {
        let mut seed = 5_u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let axes = below(4);
            let shape: Vec<_> = (0..axes).map(|_| 1 + below(7)).collect();
            let chunks: Vec<_> = (0..axes).map(|_| 1 + below(5)).collect();
            let alongs = shape.iter().map(|&length| match below(4) {
                0 => Along::List((0..below(5)).map(|_| below(length) as u64).collect()),
                1 => {
                    let (start, step) = (below(length), 1 + below(3));
                    Along::Span(Span { start, count: below((length - start).div_ceil(step) + 1), step })
                }
                _ => Along::all(length),
            });
            let alongs: Vec<_> = alongs.collect();
            let counts: Vec<_> = alongs.iter().map(Along::count).collect();
            let place_of = |axis: usize, i: usize| match &alongs[axis] {
                Along::Span(span) => span.start + i * span.step,
                Along::List(places) => places[i] as usize,
            };
            let number = |place: &[usize], shape: &[usize]| place.iter().zip(shape).fold(0, |all, (i, n)| all * n + i);
            let mut expected = vec![0; shape.iter().product()];
            for (value, place) in places(counts.clone()).enumerate() {
                let to: Vec<_> = place.iter().enumerate().map(|(axis, &i)| place_of(axis, i)).collect();
                expected[number(&to, &shape)] = value + 1;
            }
            let mut found = vec![0; expected.len()];
            let slabs = (0..axes).map(|axis| alongs[axis].slabs(chunks[axis], shape[axis]).unwrap());
            let slabs: Vec<Vec<_>> = slabs.collect();
            for place in places(slabs.iter().map(Vec::len).collect()) {
                let slabs: Vec<_> = place.iter().zip(&slabs).map(|(&i, slabs)| &slabs[i]).collect();
                let piece = Piece { place: slabs.iter().map(|slab| slab.chunk).collect(), slabs };
                let mut chunk = vec![0; chunks.iter().product()];
                piece.each(&counts, &chunks, |from, to, count| {
                    chunk[to..to + count].iter_mut().zip(from + 1..).for_each(|(out, value)| *out = value);
                });
                if let Some(from) = piece.direct(&counts, &chunks) {
                    assert!(chunk.iter().copied().eq(from + 1..from + 1 + chunk.len()));
                }
                let (mut has_all, start) = (true, &piece.place);
                for (inside, value) in places(chunks.clone()).zip(chunk) {
                    let to: Vec<_> = (0..axes).map(|axis| start[axis] * chunks[axis] + inside[axis]).collect();
                    if to.iter().zip(&shape).all(|(to, length)| to < length) {
                        found[number(&to, &shape)] = value;
                        has_all &= value > 0;
                    }
                }
                assert_eq!(has_all, piece.is_covered());
            }
            assert_eq!(found, expected, "{alongs:?} in chunks of {chunks:?}");
        }
    }

    #[test]
    fn values_that_are_all_the_same() {
        assert!(is_same(&[1, 2, 1, 2, 1, 2], &[1, 2]));
        assert!(is_same(&[1, 2], &[1, 2]));
        assert!(!is_same(&[1, 2, 1, 3], &[1, 2]));
        assert!(!is_same(&[2, 1], &[1, 2]));
    }
}
