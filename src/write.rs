//! Writes values into the chunks of an array.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::time::Duration;
use std::{fs, io};

use bolide_base::changing::{self, Changing};
use bolide_base::publish::Draft;
use bolide_base::{Error, Result, pool};
use bolide_codecs::Buffer;
use bolide_far::{Part, Written};

use crate::array::LONGEST_TEXT;
use crate::chunk::{Shards, places};
use crate::codec::{Desk, Press};
use crate::disk::patiently;
use crate::error::{argument, damaged, unsupported};
use crate::far::Files;
use crate::{Array, Span, ahead};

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

    pub(crate) fn count(&self) -> usize {
        match self {
            Along::Span(span) => span.count,
            Along::List(places) => places.len(),
        }
    }

    /// Refuse what is not inside of an axis of this length.
    pub(crate) fn check(&self, length: usize) -> Result<()> {
        let outside = |place: &dyn std::fmt::Display| argument!("{place} is not inside of an axis of {length}");
        match self {
            Along::Span(span) => {
                let last = span.count.saturating_sub(1).checked_mul(span.step);
                let last = last.and_then(|last| last.checked_add(span.start));
                let is_outside = span.step == 0 || span.count > 0 && last.is_none_or(|last| last >= length);
                if is_outside { Err(outside(&format!("{span:?}"))) } else { Ok(()) }
            }
            Along::List(places) => {
                let place = places.iter().find(|&&place| place >= length as u64);
                place.map_or(Ok(()), |place| Err(outside(place)))
            }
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
        self.check(length)?;
        match self {
            Along::Span(span) if span.step == 1 => {
                let (mut place, end) = (span.start, span.start + span.count);
                while place < end {
                    let count = (chunk - place % chunk).min(end - place);
                    add(place - span.start, place, count);
                    place += count;
                }
            }
            Along::Span(span) => (0..span.count).for_each(|i| add(i, span.start + i * span.step, 1)),
            Along::List(places) => places.iter().enumerate().for_each(|(i, &place)| add(i, place as usize, 1)),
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
pub enum Values<'a> {
    /// In the order of bytes of this computer.
    Bytes(&'a [u8]),
    AnyLength(&'a [Vec<u8>]),
}

impl Array {
    /// Write values, which come in the order of bytes of this computer, to these places of every axis. Chunks that hold
    /// nothing but the value for those that nobody wrote have no file.
    ///
    /// Every file is replaced as a whole. If somebody else changes other values of the same file at the same time, one of
    /// the two waits, so that nothing gets lost. That is only so on a disk: on a server, the last one wins.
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
        let threads = if bytes < FOR_THREADS { 1 } else { threads.min(pool::available()).max(1) };
        if let Some(uneven) = &self.uneven {
            return uneven.write(self, places, &values, threads);
        }
        let axes = places.iter().zip(&self.chunks).zip(&self.shape);
        let slabs = axes.map(|((along, &chunk), &length)| along.slabs(chunk, length)).collect::<Result<Vec<_>>>()?;
        Write { array: self, shape, values, fill: self.native_fill() }.all(&slabs, threads)
    }

    /// Take away what chunks have behind the ends of the array, for somebody who makes it longer again.
    pub(crate) fn trim(&self, threads: usize) -> Result<()> {
        if let Some(uneven) = &self.uneven {
            return uneven.cut(self).try_for_each(|part| part?.trim(threads));
        }
        let values = if self.form.kind.is_any_length() { Values::AnyLength(&[]) } else { Values::Bytes(&[]) };
        let write = Write { array: self, shape: vec![0; self.shape.len()], values, fill: self.native_fill() };
        let files = self.files();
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
        // The chunks of the file with this number.
        let pieces = |mut number: usize| {
            let mut slabs = vec![&[][..]; files.len()];
            for (slabs, files) in slabs.iter_mut().zip(&files).rev() {
                *slabs = files[number % files.len()];
                number /= files.len();
            }
            let pieces = places(slabs.iter().map(|slabs| slabs.len()).collect()).map(|place| {
                let slabs: Vec<_> = place.iter().zip(&slabs).map(|(&i, slabs)| &slabs[i]).collect();
                Piece { place: slabs.iter().map(|slab| slab.chunk).collect(), slabs }
            });
            pieces.collect::<Vec<_>>()
        };
        if let Some(far) = &array.far {
            let done = self.to_server(far, count, pieces, threads);
            // Some files may be there even after an error.
            far.has_changed();
            return done;
        }
        let (threads, inside) = self.share(threads, count);
        pool::try_run(count, threads, |number| self.to_disk(&pieces(number), inside))
    }

    /// How many threads write a file each, and how many do so together. They share the files, or else the chunks of each.
    fn share(&self, threads: usize, files: usize) -> (usize, usize) {
        if files < threads && self.array.shards.is_some() { (1, threads) } else { (threads, 1) }
    }

    /// Change the file with these chunks, which is one of them if there are no shards.
    fn to_disk(&self, pieces: &[Piece], threads: usize) -> Result<()> {
        let path = self.array.path_of(&pieces[0].place);
        let mut file = Buffer::default();
        loop {
            // Nobody else may change it between now and the end. That is so for new values of all places too: whoever has
            // read the old ones would put them back.
            let held = hold(&path)?;
            let old =
                held.as_ref().filter(|_| self.needs_old(pieces)).map(|held| self.read(held, &path)).transpose()?;
            let is_done = match (self.make(pieces, old.as_deref(), threads, &mut file)?, &held) {
                (true, held) => publish(&path, file.bytes(), held.is_some())?,
                (false, Some(_)) => remove(&path)?,
                (false, None) => true,
            };
            // If somebody has made the file meanwhile, its other values have to stay.
            if is_done {
                return Ok(());
            }
        }
    }

    /// Change so many files on a server, of which some are on their way at the same time. Nobody there can keep others away
    /// from a file.
    fn to_server<'a>(
        &self,
        far: &Files,
        count: usize,
        pieces: impl Fn(usize) -> Vec<Piece<'a>>,
        threads: usize,
    ) -> Result<()> {
        let window = ahead::window(self.bytes_of_file());
        let mut on_their_way = Vec::new();
        for first in (0..count).step_by(window) {
            let files: Vec<_> = (first..count.min(first + window)).map(&pieces).collect();
            let path = |pieces: &[Piece]| self.array.path_of(&pieces[0].place);
            let changing = files.iter().filter(|pieces| self.needs_old(pieces));
            let wanted = changing.map(|pieces| far.wanted(&path(pieces), Part::Whole(self.most_bytes())));
            let mut asked = far.ask(&wanted.collect::<Vec<_>>())?.into_iter();
            let files = files.into_iter().map(|pieces| {
                let asked = if self.needs_old(&pieces) { asked.next() } else { None };
                (pieces, asked)
            });
            let (threads, inside) = self.share(threads, files.len());
            let made = pool::map_each(files.collect(), threads, |(pieces, asked)| {
                let (path, mut file) = (path(&pieces), Buffer::default());
                let old = asked.map(|asked| asked.wait()).transpose().map_err(|error| error.at(path.display()))?;
                let has_values =
                    self.make(&pieces, old.flatten().as_ref().map(bolide_far::Piece::get), inside, &mut file)?;
                Ok::<_, Error>((path, has_values.then(|| file.bytes().to_vec())))
            })?;
            on_their_way.drain(..).try_for_each(Written::wait)?;
            let (full, empty): (Vec<_>, Vec<_>) = made.into_iter().partition(|(_, bytes)| bytes.is_some());
            let full = full.into_iter().filter_map(|(path, bytes)| Some((path, bytes?)));
            on_their_way = far.put(full.collect())?;
            far.delete(empty.into_iter().map(|(path, _)| path))?;
        }
        on_their_way.into_iter().try_for_each(Written::wait)
    }

    /// Whether some of what a file had stays there.
    fn needs_old(&self, pieces: &[Piece]) -> bool {
        // How many chunks of the array are in the same file as this one.
        let beside = |shards: &Shards| -> usize {
            let axes = pieces[0].place.iter().zip(shards.counts()).zip(self.array.grid());
            axes.map(|((place, count), chunks)| (chunks - place / count * count).min(*count)).product()
        };
        !pieces.iter().all(Piece::is_covered) || pieces.len() < self.array.shards.as_deref().map_or(1, beside)
    }

    /// The bytes that the values of one file have.
    fn bytes_of_file(&self) -> usize {
        let chunks = self.array.shards.as_ref().map_or(1, |shards| shards.counts().iter().product());
        self.array.stored * self.array.chunk_len() * chunks
    }

    /// No file that is right has more bytes than this.
    fn most_bytes(&self) -> u64 {
        match &self.array.shards {
            Some(shards) => shards.sharding.most_bytes(self.bytes_of_file()) as u64,
            None => self.array.most_bytes() as u64,
        }
    }

    /// All of a file that nobody else changes.
    fn read(&self, held: &Changing, path: &Path) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        let most = self.most_bytes();
        let read = (&**held).take(most.saturating_add(1)).read_to_end(&mut bytes);
        read.map_err(|error| Error::io(path, &error))?;
        match bytes.len() as u64 > most {
            true => Err(damaged!("{}: this file is too long", path.display())),
            false => Ok(bytes),
        }
    }

    /// Put a file together from what it had, if that matters, and the new values of these chunks. If it has nothing but the
    /// value for chunks that nobody wrote, there should be no file, and this is false.
    fn make(&self, pieces: &[Piece], old: Option<&[u8]>, threads: usize, out: &mut Buffer) -> Result<bool> {
        let made = match &self.array.shards {
            None => Press::with(|press| self.pack(&pieces[0], old, press, out)),
            Some(shards) => self.shard(shards, pieces, old, threads, out),
        };
        made.map_err(|error| error.at(self.array.path_of(&pieces[0].place).display()))
    }

    /// The same for a shard. The chunks that nobody changes stay as they are.
    fn shard(
        &self,
        shards: &Shards,
        pieces: &[Piece],
        old: Option<&[u8]>,
        threads: usize,
        out: &mut Buffer,
    ) -> Result<bool> {
        let count = shards.counts().iter().product::<usize>();
        if count > MOST_IN_SHARD {
            return Err(argument!("{count} chunks are too many for one shard. Smaller shards help"));
        }
        let old = old.map(|old| shards.sharding.apart(old, count)).transpose()?;
        let mut chunks: Vec<_> = match &old {
            Some(old) => old.iter().map(|chunk| chunk.map(Cow::Borrowed)).collect(),
            None => vec![None; count],
        };
        // What is behind the ends of the array is of no use.
        let (first, _) = shards.split(&pieces[0].place);
        for (inside, chunk) in places(shards.counts().to_vec()).zip(&mut chunks).filter(|(_, chunk)| chunk.is_some()) {
            let place = first.iter().zip(shards.counts()).zip(inside).map(|((first, count), i)| first * count + i);
            if !place.zip(self.array.grid()).all(|(place, count)| place < count) {
                *chunk = None;
            }
        }
        let number = |piece: &Piece| shards.split(&piece.place).1;
        let packed = pool::map_each(pieces.iter().collect(), threads, |piece: &Piece| {
            let (old, mut out) = (chunks[number(piece)].as_deref(), Buffer::default());
            let has_values = Press::with(|press| self.pack(piece, old, press, &mut out))?;
            Ok::<_, Error>(has_values.then(|| Cow::Owned(out.bytes().to_vec())))
        })?;
        for (piece, packed) in pieces.iter().zip(packed) {
            chunks[number(piece)] = packed;
        }
        let size = shards.sharding.join(&chunks, out)?;
        out.sized(size)?;
        Ok(chunks.iter().any(Option::is_some))
    }

    /// The same for a chunk, which is all of its file if there are no shards.
    fn pack(&self, piece: &Piece, old: Option<&[u8]>, press: &mut Press, out: &mut Buffer) -> Result<bool> {
        let array = self.array;
        let count = array.chunk_len();
        let old = old.filter(|_| !piece.is_covered());
        let bytes = match self.values {
            Values::Bytes(bytes) => bytes,
            Values::AnyLength(values) => {
                let old = old.map(|old| array.texts_in(old, &mut press.values)).transpose()?.unwrap_or_default();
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
                return if has_values { self.encode(&bytes_of(&chunk)?, press, out) } else { Ok(false) };
            }
        };
        let size = array.stored;
        let direct = piece.direct(&self.shape, &array.chunks).filter(|_| !array.form.has_swapped());
        if let Some(from) = direct {
            let chunk = &bytes[from * size..][..count * size];
            return if is_same(chunk, &self.fill) { Ok(false) } else { self.encode(chunk, press, out) };
        }
        let mut room = std::mem::take(&mut press.values);
        let chunk = room.sized(count * size)?;
        // Of a chunk at the end of an axis, a part is behind that.
        let axes = piece.place.iter().zip(&array.chunks).zip(&array.shape);
        let inside: Vec<_> = axes.map(|((place, &chunk), length)| chunk.min(length - place * chunk)).collect();
        let is_whole = inside == array.chunks;
        if !is_whole || old.is_none() && !piece.is_covered() {
            chunk.chunks_exact_mut(size).for_each(|value| value.copy_from_slice(&self.fill));
        }
        match old {
            Some(old) if is_whole => self.unpack(old, chunk)?,
            Some(old) => {
                let mut values = vec![0; count * size];
                self.unpack(old, &mut values)?;
                let slabs = inside.iter().map(|&count| Slab {
                    chunk: 0,
                    runs: vec![Run { from: 0, to: 0, count }],
                    is_covered: true,
                });
                let slabs: Vec<_> = slabs.collect();
                let all = Piece { place: Vec::new(), slabs: slabs.iter().collect() };
                all.each(&array.chunks, &array.chunks, |from, to, count| {
                    chunk[to * size..][..count * size].copy_from_slice(&values[from * size..][..count * size]);
                });
            }
            None => {}
        }
        piece.each(&self.shape, &array.chunks, |from, to, count| {
            chunk[to * size..][..count * size].copy_from_slice(&bytes[from * size..][..count * size]);
        });
        let has_values = !is_same(chunk, &self.fill);
        if has_values {
            array.form.swap(chunk);
            self.encode(chunk, press, out)?;
        }
        press.values = room;
        Ok(has_values)
    }

    /// The values that a chunk with these bytes has, in the order of this computer.
    fn unpack(&self, packed: &[u8], values: &mut [u8]) -> Result<()> {
        let array = self.array;
        let packed = array.codecs.checked(packed)?;
        let size = Desk::with(|desk| array.codecs.decode(desk, packed, &array.chunks, values))?;
        if size != values.len() {
            return Err(damaged!("a chunk has {size} bytes, and should have {}", values.len()));
        }
        array.form.swap(values);
        Ok(())
    }

    fn encode(&self, chunk: &[u8], press: &mut Press, out: &mut Buffer) -> Result<bool> {
        let size = self.array.codecs.encode(press, chunk, &self.array.chunks, out)?;
        out.sized(size)?;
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
    match patiently(is_refused, || changing::hold(path, PATIENCE)) {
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
    match patiently(is_refused, publish) {
        Ok(()) => Ok(true),
        Err(error) if !replaces && error.kind() == io::ErrorKind::AlreadyExists => Ok(false),
        Err(error) => Err(Error::io(path, &error)),
    }
}

/// Remove a file if it is there.
pub fn remove(path: &Path) -> Result<bool> {
    match patiently(is_refused, || fs::remove_file(path)) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(Error::io(path, &error)),
        _ => Ok(true),
    }
}

fn is_refused(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::PermissionDenied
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
