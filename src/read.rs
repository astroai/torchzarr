//! Which chunks a read needs, and where their values go.

use std::cell::RefCell;
use std::collections::HashMap;
use std::convert::Infallible;
use std::iter;
use std::ops::Range;
use std::slice;
use std::sync::{Arc, Mutex, PoisonError};

use bolide_base::slow::{WINDOW, is_slow, may_be_very_slow, wait_for_all};
use bolide_base::steady::steady_by;
use bolide_base::{Element, Result, Version, memory, pool};
use bolide_far::Asked;
use bolide_gather::{Block, Encoding, Gather, Goal, Origin, each_part, meanwhile, past_the_cache};

use crate::ahead::{self, Ahead};
use crate::chunk::{Chunk, Opened};
use crate::codec::{Codec, Desk, Layout, MOST_KEPT, PART, Room, fetch};
use crate::error::{argument, damaged, unsupported};
use crate::kept::Found;
use crate::part::{self, Cursor, Part, Runs, Source, Target, Values, Wanted};
use crate::{Array, ask_all};

/// With more tasks than this for each thread, it is worth to find out first how slow the files are, and it does not matter
/// that some threads get one more.
const MANY: usize = 4;

/// A chunk with so many bytes or fewer is work for a single thread, and what its file has is read in one go.
const SMALL: usize = 1 << 20;
/// A thread unpacks several chunks, up to so many bytes, before their values go where they belong.
const TOGETHER: usize = 1 << 22;
/// And no more chunks than this.
const MOST_TOGETHER: usize = 256;
/// It takes longer to start threads than to unpack fewer bytes than this.
const FOR_THREADS: usize = 1 << 18;
/// If places in a file are not further apart than this, it takes longer to look at each of them than to read all.
const NEAR: usize = 1 << 10;
/// For fewer rows, it does not matter how they are read.
const MANY_ROWS: usize = 1 << 12;
/// If one of so many short rows is wanted, it is quicker to read all of them.
const NEAR_ROWS: u64 = 1 << 6;
/// And at most so many bytes at once.
const MOST_BETWEEN: usize = 1 << 26;
/// If the parts of a row are shorter than this, it takes too long to divide the rows.
const SHORT: usize = 64;
/// Nobody packs so many bytes, or fewer, on their own.
const WIDE: usize = 1 << 12;

/// `count` places along an axis, from `start` on, and `step` apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub count: usize,
    pub step: usize,
}

impl Span {
    /// Everything in an array of this shape.
    pub fn whole(shape: &[usize]) -> Vec<Span> {
        shape.iter().map(|&count| Span::first(count)).collect()
    }

    /// The first places of an axis.
    pub fn first(count: usize) -> Span {
        Span { start: 0, count, step: 1 }
    }

    /// The places of this span that lie in a chunk: which of them these are, and where they are in the chunk.
    fn inside(&self, chunk: usize, length: usize) -> (Range<usize>, Span) {
        self.within(chunk * length..(chunk + 1) * length)
    }

    /// The same for any part of the axis.
    pub(crate) fn within(&self, Range { start: begin, end }: Range<usize>) -> (Range<usize>, Span) {
        let before = |place: usize| place.saturating_sub(self.start).div_ceil(self.step).min(self.count);
        let range = before(begin)..before(end);
        let inner = Span {
            start: (self.start + range.start * self.step).saturating_sub(begin),
            count: range.len(),
            step: self.step,
        };
        (range, inner)
    }

    /// The chunks that hold any of these places.
    fn chunks(&self, length: usize) -> impl Iterator<Item = usize> + use<> {
        let chunks: Vec<_> = match self.count {
            0 => Vec::new(),
            // With wide steps, there can be chunks without a place.
            n if self.step > length => (0..n).map(|i| (self.start + i * self.step) / length).collect(),
            n => (self.start / length..=(self.start + (n - 1) * self.step) / length).collect(),
        };
        chunks.into_iter()
    }
}

/// Rows that follow each other in a chunk as they do in the result.
struct Strip {
    chunk: usize,
    rows: Range<usize>,
}

/// What one thread does: rows that lie in the same chunks, and a range of the first axis behind them.
struct Task<'a> {
    /// The chunks, along the axes of the rows.
    place: Vec<usize>,
    /// The part of the section that this is about.
    range: Range<usize>,
    /// Rows of these chunks, in the order of the result.
    rows: Arc<Vec<Range<usize>>>,
    /// The memory for them. Every one of these is for one or several rows.
    outs: Vec<&'a mut [u8]>,
}

/// How threads share the tasks.
#[derive(Clone, Copy)]
enum Way {
    /// Each does some of them alone.
    Alone,
    /// All do one after the other, and each of them a part of every chunk.
    Parts(usize),
    /// The same with some of the chunks for each.
    Chunks(usize),
}

impl Array {
    /// All numbers of a small array.
    pub fn values<T: Element>(&self) -> Result<Vec<T>> {
        let dtype = self.dtype()?;
        if dtype != T::DTYPE {
            let (name, wanted) = (dtype.name(), T::DTYPE.name());
            return Err(unsupported!("{}: its type is {name}, and should be {wanted}", self.path().display()));
        }
        let mut values = bolide_base::Array::new(dtype, &self.shape)?;
        self.read(&Span::whole(&self.shape), values.bytes_mut(), 1)?;
        Ok(values.numbers::<T>().to_vec())
    }

    /// Read a part of the array: a span of every axis.
    pub fn read(&self, spans: &[Span], out: &mut [u8], threads: usize) -> Result<()> {
        self.check(0, spans)?;
        let Some((first, rest)) = spans.split_first().filter(|_| self.has_long_rows(spans)) else {
            return self.read_rows(0, &[0], spans, out, threads);
        };
        let rows: Vec<_> = (0..first.count).map(|i| (first.start + i * first.step) as u64).collect();
        self.read_rows(1, &rows, rest, out, threads)
    }

    /// Whether a read of these spans should be one of rows, for [`Array::read_rows`]. If they are short, there are so many
    /// that it takes longer to look at each of them than to copy it, so there should be a single one that has all.
    pub(crate) fn has_long_rows(&self, spans: &[Span]) -> bool {
        let (Some((first, rest)), Some((_, chunk))) = (spans.split_first(), self.chunks.split_first()) else {
            return false;
        };
        let row_bytes = rest.iter().map(|span| span.count).product::<usize>() * self.stored;
        // Between wide steps, there can be blocks that nobody has to unpack.
        let step = first.step.saturating_mul(chunk.iter().product::<usize>() * self.stored);
        row_bytes >= SHORT || step >= WIDE
    }

    pub(crate) fn check(&self, axes: usize, section: &[Span]) -> Result<()> {
        if axes + section.len() != self.shape.len() {
            let text = format!("the array has {} axes, and not {}", self.shape.len(), axes + section.len());
            return Err(argument!("{}: {text}", self.path().display()));
        }
        for (span, &length) in section.iter().zip(&self.shape[axes..]) {
            let last = span.count.saturating_sub(1).checked_mul(span.step);
            let last = last.and_then(|n| n.checked_add(span.start));
            if span.step == 0 || span.count > 0 && last.is_none_or(|last| last >= length) {
                return Err(argument!("{}: {span:?} is not inside of an axis of {length}", self.path().display()));
            }
        }
        Ok(())
    }

    /// Read rows, each of which is one place on the first `axes` axes, and a span of every other axis. The rows are
    /// counted as if those first axes were one: with 10 times and 45 baselines, row 50 is time 1 and baseline 5.
    pub fn read_rows(&self, axes: usize, rows: &[u64], section: &[Span], out: &mut [u8], threads: usize) -> Result<()> {
        let mut read = self.read_of(axes, rows, section)?;
        let wanted = rows.len() * section.iter().map(|span| span.count).product::<usize>() * read.out_size;
        if out.len() != wanted {
            return Err(argument!("{}: {wanted} bytes do not fit into {}", self.path().display(), out.len()));
        }
        let threads = threads.min(pool::available()).max(1);
        if axes == 1 && !out.is_empty() && self.are_near(rows, section) {
            return self.read_near(rows, section, out, threads);
        }
        let done = match &self.uneven {
            _ if out.is_empty() => Ok(()),
            Some(uneven) => uneven.read(self, axes, rows, section, out, threads),
            None => read.all(out, threads),
        };
        done.map_err(|error| error.at(self.path().display()))
    }
}

impl Array {
    /// Whether these are many short rows, and so close together that it is quicker to read all that is between them too.
    fn are_near(&self, rows: &[u64], section: &[Span]) -> bool {
        if rows.len() < MANY_ROWS || self.has_long_rows(&[&[Span::first(1)], section].concat()) {
            return false;
        }
        let step = self.chunks[0].max(1) as u64;
        self.parts_of(rows, section).all(|rows| {
            let (first, last) = ends(rows);
            let mut counts = vec![0; ((last / step - first / step) as usize).saturating_add(1).min(rows.len())];
            // Mostly, a row is in the same chunk as the one before it, and it takes a while to find another one.
            let (mut start, mut chunk) = (u64::MAX, 0);
            let is_counted = rows.iter().all(|&row| {
                if row.wrapping_sub(start) >= step {
                    (start, chunk) = (row / step * step, (row / step - first / step) as usize);
                }
                counts.get_mut(chunk).map(|count| *count += 1).is_some()
            });
            // Nobody needs a chunk without any of these rows.
            is_counted && counts.iter().all(|&count| count * NEAR_ROWS >= step.min(last - first + 1))
        })
    }

    /// Rows that are in order can be read in parts, so that the memory for what is between them has a limit.
    fn parts_of<'a>(&self, rows: &'a [u64], section: &[Span]) -> impl Iterator<Item = &'a [u64]> + use<'a> {
        let step = self.chunks[0].max(1);
        let row_bytes = section.iter().map(|span| span.count).product::<usize>() * self.stored;
        let most = ((MOST_BETWEEN / row_bytes.max(1)).next_multiple_of(step)) as u64;
        let (is_sorted, mut rest) = (rows.is_sorted(), rows);
        iter::from_fn(move || {
            let end = (rest.first()? / step as u64 * step as u64).saturating_add(most);
            let count = if is_sorted { rest.partition_point(|&row| row < end) } else { rest.len() };
            let (part, after) = rest.split_at(count);
            rest = after;
            Some(part)
        })
    }

    /// Read those.
    fn read_near(&self, rows: &[u64], section: &[Span], mut out: &mut [u8], threads: usize) -> Result<()> {
        let row_bytes = out.len() / rows.len();
        for rows in self.parts_of(rows, section) {
            let (some, after) = out.split_at_mut(rows.len() * row_bytes);
            out = after;
            let (first, last) = ends(rows);
            let all = Span { start: first as usize, count: (last - first + 1) as usize, step: 1 };
            let mut between = memory::Buffer::new(all.count * row_bytes)?;
            self.read(&[&[all], section].concat(), &mut between, threads)?;
            let parts = rows.chunks(MANY_ROWS).zip(some.chunks_mut(MANY_ROWS * row_bytes)).collect();
            pool::run_each(parts, threads, |(rows, out)| {
                match row_bytes {
                    1 => pick::<1>(&between, first, rows, out),
                    2 => pick::<2>(&between, first, rows, out),
                    4 => pick::<4>(&between, first, rows, out),
                    8 => pick::<8>(&between, first, rows, out),
                    _ => {
                        for (row, out) in rows.iter().zip(out.chunks_mut(row_bytes)) {
                            out.copy_from_slice(&between[(row - first) as usize * row_bytes..][..row_bytes]);
                        }
                    }
                }
                Ok::<_, bolide_base::Error>(())
            })?;
        }
        Ok(())
    }
}

/// The first and the last one of some rows in any order.
fn ends(rows: &[u64]) -> (u64, u64) {
    rows.iter().fold((u64::MAX, 0), |(first, last), &row| (first.min(row), last.max(row)))
}

/// Copy some rows of `N` bytes from all of them that begin with `first`.
fn pick<const N: usize>(all: &[u8], first: u64, rows: &[u64], out: &mut [u8]) {
    let all = all.as_chunks::<N>().0;
    for (row, out) in rows.iter().zip(out.as_chunks_mut::<N>().0) {
        *out = all[(row - first) as usize];
    }
}

impl Array {
    /// Ask for the first chunks, which are all of a small array: the server, or the system if reads are slow at the moment.
    /// What comes from a server is only there for as long as somebody has the answer.
    pub fn ask(&self) -> Vec<Asked> {
        if let Some(uneven) = &self.uneven {
            return uneven.first(self).iter().flat_map(|part| part.ask()).collect();
        }
        // Nobody knows how long text is, but chunks of it are short.
        let bytes = self.size().map_or(0, |_| self.stored * self.chunk_len());
        let (places, opened) = (self.places().take(ahead::window(bytes)), self.opened());
        if let Some(far) = &self.far {
            let places: Vec<_> = places.collect();
            let mut asked = self.ask_tables(far, &places);
            asked.extend(self.ask_for(far, &places, &opened).unwrap_or_default().into_iter().flatten());
            return asked;
        }
        if is_slow() {
            for chunk in places.map_while(|place| self.chunk(&place, &opened).ok()).flatten() {
                chunk.prepare(0..chunk.size().min(WINDOW));
            }
        }
        Vec::new()
    }

    /// Ask in the same way for the chunks that [`Array::read_rows`] needs for the same, but for no more than makes sense.
    pub fn ask_rows(&self, axes: usize, rows: &[u64], section: &[Span]) -> Vec<Asked> {
        if self.far.is_some() || self.uneven.is_some() {
            return ask_all(&[(self, axes, rows, section)]);
        }
        if is_slow()
            && let Ok(read) = self.read_of(axes, rows, section)
        {
            read.ask(&self.places_ahead(axes, rows, section, 1));
        }
        Vec::new()
    }

    /// The first chunks that a read of rows needs and that are not here, if it shares its memory with so many others.
    pub(crate) fn places_ahead(&self, axes: usize, rows: &[u64], section: &[Span], sharing: usize) -> Vec<Vec<usize>> {
        let Ok(read) = self.read_of(axes, rows, section) else { return Vec::new() };
        let mut places: Vec<_> = read.strips().map(|strip| strip.chunk).collect();
        places.dedup();
        let files = places.iter().flat_map(|&place| read.chunks(&read.unfold(place), section));
        if self.far.is_none() {
            return files.take(read.window().div_ceil(sharing)).collect();
        }
        files.filter(|place| !self.is_here(place)).take(ahead::window(read.chunk_bytes()).div_ceil(sharing)).collect()
    }

    /// Unpack a chunk once for several boxes, each of which needs something of it. The step of every span is 1.
    pub(crate) fn read_together(
        &self,
        place: &[usize],
        boxes: &[(&[Span], &Mutex<&mut [u8]>)],
        threads: usize,
    ) -> Result<()> {
        let axes = self.shape.len().min(1);
        let (size, out_size, opened) = (self.stored, self.size()?, self.opened());
        let read = Read { array: self, axes, rows: &[], section: &[], size, out_size, opened };
        // The rows of the chunk that each box wants, and where they go.
        let inside = boxes.iter().map(|(spans, _)| match axes {
            0 => (0..1, Span::first(1)),
            _ => spans[0].inside(place[0], self.chunks[0]),
        });
        let (ranges, rows): (Vec<_>, Vec<_>) =
            inside.map(|(range, inner)| (range, inner.start..inner.start + inner.count)).unzip();
        let parts = boxes.iter().zip(&rows);
        let parts = parts.map(|((spans, _), rows)| read.part(place.to_vec(), &spans[axes..], slice::from_ref(rows)));
        let parts: Vec<_> = parts.collect();
        let all = part::union(&parts);
        let done = Room::with(1, |rooms| {
            let values = read.read_part(&all.part(&parts[0]), None, &mut rooms[0], threads)?;
            for (((_, out), range), part) in boxes.iter().zip(ranges).zip(&parts) {
                let row_bytes = part.section.iter().map(|span| span.count).product::<usize>() * out_size;
                let same = matches!(values, Values::Same { .. }).then(|| part.same(&self.fill));
                let source =
                    Source { part, values: same.as_ref().unwrap_or(&values), chunk: rooms[0].unpacked.bytes() };
                let mut out = out.lock().unwrap_or_else(PoisonError::into_inner);
                let out = &mut out[range.start * row_bytes..range.end * row_bytes];
                Target { rows: part.wanted.rows, outs: &mut [out], row_bytes }.copy(&[source], threads)?;
            }
            Ok(())
        });
        done.map_err(|error: bolide_base::Error| error.at(self.path().display()))
    }

    /// Whether these rows of the first `axes` axes are there, and a section of the others.
    pub(crate) fn check_rows(&self, axes: usize, rows: &[u64], section: &[Span]) -> Result<()> {
        self.check(axes, section)?;
        let count = self.shape[..axes].iter().product::<usize>() as u64;
        if let Some(row) = rows.iter().find(|&&row| row >= count) {
            return Err(argument!("{}: there is no row {row}, because there are {count}", self.path().display()));
        }
        Ok(())
    }

    fn read_of<'a>(&'a self, axes: usize, rows: &'a [u64], section: &'a [Span]) -> Result<Read<'a>> {
        self.check_rows(axes, rows, section)?;
        Ok(Read { array: self, axes, rows, section, size: self.stored, out_size: self.size()?, opened: self.opened() })
    }
}

/// One call of [`Array::read_rows`].
struct Read<'a> {
    array: &'a Array,
    axes: usize,
    rows: &'a [u64],
    section: &'a [Span],
    /// Bytes of a value in a chunk, and in the result.
    size: usize,
    out_size: usize,
    opened: Opened,
}

impl Read<'_> {
    fn all(&mut self, out: &mut [u8], threads: usize) -> Result<()> {
        let row_bytes = self.out_size * self.section.iter().map(|span| span.count).product::<usize>();
        let (tasks, way) = self.tasks(out, row_bytes, threads);
        if let Some(far) = &self.array.far {
            let places = tasks.iter().flat_map(|task| self.chunks(&task.place, &self.section_of(&task.range)));
            let places: Vec<_> = places.filter(|place| !self.array.is_here(place)).collect();
            self.array.find_shards(far, &places, &self.opened)?;
            self.opened.ahead = Some(Ahead::new(places, ahead::window(self.chunk_bytes())));
        }
        if !matches!(way, Way::Alone) {
            return tasks.into_iter().try_for_each(|task| match way {
                Way::Chunks(_) if may_be_very_slow() => {
                    let files = self.chunks(&task.place, &self.section_of(&task.range));
                    meanwhile(|| self.ask(&files[..files.len().min(self.window())]), || self.run(task, way))
                }
                _ => self.run(task, way),
            });
        }
        if self.array.far.is_some() {
            return pool::run_each(tasks, threads, |task| self.run(task, Way::Alone));
        }
        // Every task reads as many files as the others, apart from those at the end.
        let each = self.chunks(&tasks[0].place, &self.section_of(&tasks[0].range)).len();
        // Rows from two chunks can alternate in the result, and then two threads would write close to each other.
        let (mut tasks, mut is_first) = (pool::far_apart(tasks, threads).into_iter(), true);
        while tasks.len() > 0 {
            // The threads that decode chunks are too few to wait until all files are open, if those are far away. Then
            // many others go ahead of them. Whether files are far away is known after a few.
            let is_far = may_be_very_slow();
            let count = match is_first {
                _ if is_far => self.window().div_ceil(each),
                true if tasks.len() > MANY * threads => threads,
                _ => tasks.len(),
            };
            is_first = false;
            let some: Vec<_> = tasks.by_ref().take(count).collect();
            let places: Vec<_> = some.iter().map(|task| (task.place.clone(), task.range.clone())).collect();
            let files = |(place, range): &(Vec<usize>, Range<usize>)| self.chunks(place, &self.section_of(range));
            if is_far {
                let ask = || self.ask(&places.iter().flat_map(files).collect::<Vec<_>>());
                meanwhile(ask, || pool::run_each(some, threads, |task| self.run(task, Way::Alone)))?;
            } else {
                let ask = |i: usize| self.ask(&files(&places[i]));
                each_part(some, each * self.chunk_bytes(), threads, ask, |task| self.run(task, Way::Alone))?;
            }
        }
        Ok(())
    }

    fn chunk_bytes(&self) -> usize {
        self.array.chunk_len() * self.size
    }

    /// Nobody asks for more chunks than this before the first of them is read.
    fn window(&self) -> usize {
        (WINDOW as usize / self.chunk_bytes().max(1)).clamp(1, 4096)
    }

    /// The section with only this range of its first axis.
    fn section_of(&self, range: &Range<usize>) -> Vec<Span> {
        let mut section = self.section.to_vec();
        if let Some(span) = section.first_mut() {
            span.start += range.start * span.step;
            span.count = range.len();
        }
        section
    }

    /// The places of the chunks that a section needs at this place of the rows.
    fn chunks(&self, place: &[usize], section: &[Span]) -> Vec<Vec<usize>> {
        let trailing = chunks_of(section, &self.array.chunks[self.axes..]).into_iter();
        trailing.map(|trailing| [place, &trailing].concat()).collect()
    }

    /// Ask the system for these chunks. If that fails, so will reading.
    fn ask(&self, places: &[Vec<usize>]) {
        let asked = wait_for_all(places.len(), |i| {
            if let Some(chunk) = self.array.chunk(&places[i], &self.opened)? {
                chunk.prepare(0..chunk.size().min(WINDOW));
            }
            Ok(())
        });
        drop(asked);
    }

    /// The chunk that has a place on the first `axes` axes, and where it is there. The place, the chunks and the places in a
    /// chunk are all counted as if those axes were one.
    fn place(&self, axes: usize, mut place: usize) -> (usize, usize) {
        let (shape, chunks) = (&self.array.shape, &self.array.chunks);
        let (mut chunk, mut chunk_step, mut inside, mut step) = (0, 1, 0, 1);
        for axis in (0..axes).rev() {
            let i = place % shape[axis];
            place /= shape[axis];
            chunk += i / chunks[axis] * chunk_step;
            chunk_step *= shape[axis].div_ceil(chunks[axis]);
            inside += i % chunks[axis] * step;
            step *= chunks[axis];
        }
        (chunk, inside)
    }

    /// All rows, in the order of the result.
    fn strips(&self) -> impl Iterator<Item = Strip> {
        let last = self.axes.checked_sub(1);
        let (length, step) = last.map_or((1, 1), |axis| (self.array.shape[axis], self.array.chunks[axis]));
        let (count, mut rest) = (length.div_ceil(step), self.rows);
        // The last place on the other axes, which is mostly that of the next strip as well.
        let mut known = None;
        iter::from_fn(move || {
            let &row = rest.first()?;
            let (before, along) = (row as usize / length, row as usize % length);
            let (chunk, inside) = match known {
                Some((place, found)) if place == before => found,
                _ => {
                    let found = self.place(last.unwrap_or(0), before);
                    known = Some((before, found));
                    found
                }
            };
            let most = (step - along % step).min(length - along);
            let is_next = |(row, next): &(&u64, u64)| *row == next;
            let n = rest.iter().take(most).zip(row..).take_while(is_next).count();
            rest = &rest[n..];
            let start = inside * step + along % step;
            Some(Strip { chunk: chunk * count + along / step, rows: start..start + n })
        })
    }

    /// The place of a chunk on each axis of the rows.
    fn unfold(&self, mut chunk: usize) -> Vec<usize> {
        let mut place = vec![0; self.axes];
        for axis in (0..self.axes).rev() {
            let count = self.array.shape[axis].div_ceil(self.array.chunks[axis]);
            place[axis] = chunk % count;
            chunk /= count;
        }
        place
    }

    /// Share the result out among the chunks, and say how threads should share these tasks. Each task gets what it writes to,
    /// and nobody else has that.
    fn tasks<'b>(&self, out: &'b mut [u8], row_bytes: usize, threads: usize) -> (Vec<Task<'b>>, Way) {
        let whole = 0..self.section.first().map_or(1, |span| span.count);
        let (mut tasks, mut rows): (Vec<Task>, Vec<Vec<Range<usize>>>) = (Vec::new(), Vec::new());
        // The task of every chunk, and the last ones of these once more, because it takes a while to find one.
        let (mut known, mut last) = (HashMap::new(), [(usize::MAX, 0); 64]);
        let (mut strips, mut rest) = (self.strips().peekable(), out);
        while let Some(Strip { chunk, rows: first }) = strips.next() {
            let near = &mut last[chunk % 64];
            if near.0 != chunk {
                let task = *known.entry(chunk).or_insert_with(|| {
                    tasks.push(Task {
                        place: self.unfold(chunk),
                        range: whole.clone(),
                        rows: Arc::default(),
                        outs: Vec::new(),
                    });
                    rows.push(Vec::new());
                    tasks.len() - 1
                });
                *near = (chunk, task);
            }
            let (task, mut count) = (near.1, 0);
            let mut add = |strip: Range<usize>| {
                count += strip.len();
                match rows[task].last_mut() {
                    Some(last) if last.end == strip.start => last.end = strip.end,
                    _ => rows[task].push(strip),
                }
            };
            add(first);
            while let Some(strip) = strips.next_if(|strip| strip.chunk == chunk) {
                add(strip.rows);
            }
            let (out, after) = rest.split_at_mut(count * row_bytes);
            rest = after;
            tasks[task].outs.push(out);
        }
        for (task, rows) in tasks.iter_mut().zip(rows) {
            task.rows = Arc::new(rows);
        }
        let axes = self.section.iter().zip(&self.array.chunks[self.axes..]);
        let mut axes = axes.map(|(span, &length)| span.chunks(length).map(move |chunk| span.inside(chunk, length).0));
        let ranges: Vec<_> = axes.next().into_iter().flatten().collect();
        let count = axes.fold(ranges.len().max(1), |count, ranges| count * ranges.count());
        // So many threads have something to do all the time, if they share so many pieces of work.
        let busy = |count: usize| count as f64 / count.div_ceil(threads).max(1) as f64;
        let (codecs, chunk_bytes) = (&self.array.codecs, self.chunk_bytes());
        let parts = chunk_bytes / codecs.part_bytes().unwrap_or(chunk_bytes).max(1);
        // Every row of a part would be a read of its own.
        let is_plain = codecs.codec == Codec::Nothing && chunk_bytes > SMALL && self.rows.len() > 1;
        let is_short = row_bytes < SHORT * ranges.len();
        // Each of these is more work than the one before, so it has to be better by this factor.
        let (mut way, mut best, mut is_divided) = (Way::Alone, busy(tasks.len()), false);
        for (other, count, is_possible, factor) in [
            (Way::Alone, tasks.len() * ranges.len(), !is_plain && !is_short, 1.25),
            (Way::Parts(threads), parts, chunk_bytes > SMALL, 1.5),
            (Way::Chunks(threads), count, count * chunk_bytes >= FOR_THREADS, 1.5),
        ] {
            if is_possible && busy(count) > factor * best {
                (way, best, is_divided) = (other, busy(count), matches!(other, Way::Alone));
            }
        }
        if !is_divided {
            return (tasks, way);
        }
        // Each is divided along the next axis.
        let bytes = row_bytes / whole.end;
        let divided = pool::map_each(tasks, threads, |task| {
            let count = task.outs.iter().map(|out| out.len() / row_bytes).sum();
            let parts = ranges.iter().map(|range| Task {
                place: task.place.clone(),
                range: range.clone(),
                rows: task.rows.clone(),
                outs: Vec::with_capacity(count),
            });
            let mut parts: Vec<_> = parts.collect();
            for mut row in task.outs.into_iter().flat_map(|out| out.chunks_mut(row_bytes)) {
                for part in &mut parts {
                    let (some, after) = row.split_at_mut(part.range.len() * bytes);
                    row = after;
                    part.outs.push(some);
                }
            }
            Ok::<_, Infallible>(parts)
        });
        let Ok(divided) = divided;
        (divided.into_iter().flatten().collect(), way)
    }

    fn run(&self, task: Task, way: Way) -> Result<()> {
        let array = self.array;
        let Task { place, range, rows, mut outs } = task;
        let section = self.section_of(&range);
        let mut wanted = rows.to_vec();
        part::join(&mut wanted);
        let mut target = Target {
            rows: &rows,
            outs: &mut outs,
            row_bytes: section.iter().map(|span| span.count).product::<usize>() * self.out_size,
        };
        let part = |trailing: &[usize]| self.part([&*place, trailing].concat(), &section, &wanted);
        let places = chunks_of(&section, &array.chunks[self.axes..]);
        // The chunks of all polarizations fill the same bytes of the cache.
        let least = if self.chunk_bytes() <= MOST_KEPT / part::MOST { part::MOST } else { 1 };
        let most = (TOGETHER / self.chunk_bytes().max(1)).min(MOST_TOGETHER);
        let (threads, together) = match way {
            Way::Alone => (1, most.max(least)),
            Way::Parts(threads) => (threads, most.max(least)),
            Way::Chunks(threads) => (threads, most.max(1) * threads),
        };
        Room::with(places.len().min(together), |rooms| {
            for places in places.chunks(together) {
                let chunks = places.iter().zip(&mut *rooms);
                let read = if matches!(way, Way::Chunks(_)) {
                    pool::map_each(chunks.collect(), threads, |(trailing, room)| {
                        let part = part(trailing);
                        let values = self.read_part(&part, None, room, 1)?;
                        Ok((part, values, room.unpacked.bytes()))
                    })
                } else {
                    let read = chunks.map(|(trailing, room)| {
                        let part = part(trailing);
                        let values = self.read_part(&part, Some(&mut target), room, threads)?;
                        Ok((part, values, room.unpacked.bytes()))
                    });
                    read.collect::<Result<Vec<_>>>()
                }?;
                let sources = read.iter().map(|(part, values, chunk)| Source { part, values, chunk });
                target.copy(&sources.collect::<Vec<_>>(), threads)?;
            }
            Ok(())
        })?;
        for out in &mut outs {
            array.form.swap(out);
            array.form.tidy(out);
        }
        Ok(())
    }

    /// What is wanted of a chunk: these rows, and a section of the axes behind them.
    fn part<'b>(&'b self, place: Vec<usize>, section: &'b [Span], rows: &'b [Range<usize>]) -> Part<'b> {
        let runs = self.runs(section, &place[self.axes..]);
        let row_bytes = self.array.chunks[self.axes..].iter().product::<usize>() * self.size;
        let out_bytes = section.iter().map(|span| span.count).product::<usize>() * self.out_size;
        Part {
            kept: &self.array.kept,
            number: self.array.number(&place),
            place,
            section,
            chunk_bytes: self.chunk_bytes(),
            takes_all: out_bytes == row_bytes && runs.is_one(row_bytes),
            bytes: rows.iter().map(Range::len).sum::<usize>() * runs.bytes(),
            wanted: Wanted { rows, row_bytes, part: runs.range() },
            runs,
        }
    }

    /// Read what is wanted of a chunk, and read it again if another program changes its file meanwhile. With a target, the
    /// values can go there at once.
    fn read_part(&self, part: &Part, target: Option<&mut Target>, room: &mut Room, threads: usize) -> Result<Values> {
        let (array, place) = (self.array, &*part.place);
        // What somebody has unpacked before may still be here.
        let mut found = part.find(|| match array.far {
            Some(_) => Some(self.opened.version),
            None => Version::at(&array.path_of(place)).ok(),
        });
        if found.is_all() {
            return Ok(Values::Here(found));
        }
        let (mut tries, memory) = (0, RefCell::new((target, room)));
        let once = || {
            let (target, room) = &mut *memory.borrow_mut();
            if tries > 0 {
                array.forget(place, &self.opened);
            }
            tries += 1;
            let Some(chunk) = array.chunk(place, &self.opened)? else {
                return Ok(part.same(&array.fill));
            };
            // Zstandard makes the most out of chunks that are all the same, with 4 bytes for 128 kilobytes.
            if (part.chunk_bytes >> 16) as u64 > chunk.size() {
                let (bytes, size) = (part.chunk_bytes, chunk.size());
                return Err(damaged!("a chunk of {bytes} bytes has only {size} in its file"));
            }
            // Somebody may have replaced the file since then.
            let found = std::mem::take(&mut found);
            let is_same = found.version() == Some(chunk.version());
            let found = if is_same { found } else { Found::default() };
            let values = self.unpack(&chunk, part, found, target.as_deref_mut(), room, threads);
            chunk.check()?;
            let values = values?;
            let version = chunk.version();
            if let Some(bytes) = chunk.piece().filter(|_| part.is_small(part.chunk_bytes)) {
                let is_one_block = !matches!(array.codecs.codec, Codec::Blosc(..));
                array.kept.keep_packed(part.number, (version, bytes), is_one_block);
            }
            Ok(values)
        };
        steady_by(once, |values| {
            let (target, room) = &*memory.borrow();
            part.print(values, room.unpacked.bytes(), target.as_deref())
        })
    }

    /// Read what is wanted of a chunk and not `found`.
    fn unpack(
        &self,
        chunk: &Chunk,
        part: &Part,
        found: Found,
        target: Option<&mut Target>,
        Room { packed, unpacked }: &mut Room,
        threads: usize,
    ) -> Result<Values> {
        let codecs = &self.array.codecs;
        // If it is wanted as a whole, that is read first. For a small chunk without compression, that is quicker than to look
        // for the values of every row.
        let is_field = self.size != self.out_size;
        let is_quicker = part.chunk_bytes <= SMALL && !part.takes_all && !part.is_small(part.chunk_bytes) || is_field;
        let is_dense = part.wanted.rows.len() > part.chunk_bytes / NEAR;
        let is_quicker = is_quicker || is_dense || target.is_none();
        let is_whole = codecs.wants_whole(chunk) || codecs.codec == Codec::Nothing && is_quicker;
        let mut packed = Some(packed);
        // What has come from a server is in memory already.
        let mut load = || match (chunk.bytes(), packed.take()) {
            (None, Some(packed)) => {
                fetch(chunk, packed.sized(chunk.size() as usize)?, threads)?;
                codecs.checked(packed.bytes())
            }
            (bytes, _) => codecs.checked(bytes.unwrap_or_default()),
        };
        let bytes = is_whole.then(&mut load).transpose()?;
        match (codecs.layout(chunk, bytes, part.chunk_bytes)?, target) {
            (Layout::Blocks(blocks), target) => {
                part.read_blocks(chunk, bytes, &blocks, found, (target, unpacked), threads)
            }
            (Layout::Plain(base), Some(target)) if !is_whole => {
                let base = chunk.place(&(base..base)).start;
                self.gather(chunk.origin(), base, part, target, threads)?;
                Ok(Values::Placed)
            }
            (_, target) => {
                let bytes = bytes.map_or_else(load, Ok)?;
                let unpack = |out: &mut [u8]| Desk::with(|desk| codecs.decode(desk, bytes, &self.array.chunks, out));
                part.read_whole(chunk, unpack, (target, unpacked))
            }
        }
    }

    /// Read rows of a chunk whose file has the values as they are, from the byte `base` on.
    fn gather(&self, file: Arc<dyn Origin>, base: u64, part: &Part, target: &mut Target, threads: usize) -> Result<()> {
        let (section, place) = (part.section, &part.place[self.axes..]);
        // One row, first of all. Then `near` and `far` are the values of a row of the chunk, and of the result.
        let mut row = Block::run(base, 0, 0, 1);
        let (mut near, mut far) = (1, 1);
        for (axis, &length) in self.array.chunks[self.axes..].iter().enumerate().rev() {
            let (range, inner) = section[axis].inside(place[axis], length);
            row.from += (inner.start * near) as u64;
            row.to += range.start * far;
            row.repeat(inner.count, (inner.step * near) as u64, far);
            near *= length;
            far *= section[axis].count;
        }
        let (row_bytes, encoding) = (far * self.size, Encoding::Plain { size: self.size, swapped: None });
        let step = (PART / row_bytes).max(1);
        let read = |rows: &[Range<usize>], goal: Goal| {
            let (mut gather, mut done) = (Gather::new(&file, encoding, goal), 0);
            for rows in rows {
                let mut block = row.clone();
                block.from += (rows.start * near) as u64;
                block.to += done * far;
                block.repeat(rows.len(), near as u64, far);
                gather.add(block)?;
                done += rows.len();
            }
            gather.finish()
        };
        if let [out] = &mut *target.outs {
            let mut cursor = Cursor::new(target.rows);
            let count = out.len().div_ceil(step * row_bytes);
            let parts: Vec<_> = (0..count).map(|_| cursor.take(step)).collect();
            if past_the_cache(out, step * row_bytes, threads, |i, goal| read(&parts[i], goal))? {
                return Ok(());
            }
        }
        let step = if threads < 2 { usize::MAX / row_bytes } else { step };
        let mut cursor = Cursor::new(target.rows);
        let outs = target.outs.iter_mut().flat_map(|out| out.chunks_mut(step * row_bytes));
        let parts = outs.map(|out| (cursor.take(out.len() / row_bytes), out));
        let (rows, outs): (Vec<_>, Vec<_>) = parts.unzip();
        each_part(
            rows.iter().zip(outs).collect(),
            PART,
            threads,
            |i| drop(read(&rows[i], Goal::Ask)),
            |(rows, out)| read(rows, Goal::Read(out)),
        )
    }

    /// The bytes of a row that a chunk has, by its place along the axes behind the rows. They come in the order of the
    /// chunk.
    fn runs(&self, section: &[Span], place: &[usize]) -> Runs {
        let chunks = &self.array.chunks[self.axes..];
        let mut runs = Runs::one(self.array.start, 0, self.out_size);
        // Bytes from one place of an axis to the next, in the chunk and in the result.
        let (mut near, mut far) = (self.size, self.out_size);
        for axis in (0..section.len()).rev() {
            let (range, inner) = section[axis].inside(place[axis], chunks[axis]);
            for (from, to) in &mut runs.starts {
                (*from, *to) = (*from + inner.start * near, *to + range.start * far);
            }
            let step = inner.step * near;
            if runs.is_one(near) && near == far && inner.step == 1 {
                runs.size = inner.count * near;
            } else if runs.count == 1 {
                runs = Runs { count: inner.count, near: step, far, ..runs };
            } else if inner.count != 1 {
                let starts = &runs.starts;
                let copies =
                    (0..inner.count).flat_map(|i| starts.iter().map(move |(from, to)| (from + i * step, to + i * far)));
                runs.starts = copies.collect();
            }
            near *= chunks[axis];
            far *= section[axis].count;
        }
        runs
    }
}

/// The places of all chunks that a section needs.
pub fn chunks_of(section: &[Span], chunks: &[usize]) -> Vec<Vec<usize>> {
    let mut places = vec![Vec::new()];
    for (span, &length) in section.iter().zip(chunks) {
        let longer = |place: &Vec<usize>| {
            let place = place.clone();
            span.chunks(length).map(move |chunk| [&*place, &[chunk]].concat())
        };
        places = places.iter().flat_map(longer).collect();
    }
    places
}

#[cfg(test)]
mod tests {
    use bolide_base::Error;

    use super::*;
    use crate::Group;

    #[test]
    fn what_is_not_in_an_array_is_an_error() {
        let folder = std::env::temp_dir().join(format!("torchzarr-arguments-{}", std::process::id()));
        std::fs::create_dir_all(folder.join("a/c/0")).unwrap();
        std::fs::write(folder.join("zarr.json"), r#"{"zarr_format": 3, "node_type": "group"}"#).unwrap();
        let about = r#"{"zarr_format": 3, "node_type": "array", "shape": [2, 3], "data_type": "int16", "fill_value": 7,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 3]}},
            "chunk_key_encoding": {"name": "default"},
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}]}"#;
        std::fs::write(folder.join("a/zarr.json"), about).unwrap();
        std::fs::write(folder.join("a/c/0/0"), [1, 0, 2, 0, 3, 0]).unwrap();
        let array = Group::open(&folder).unwrap().array("a").unwrap();
        // Nobody has written the second chunk.
        assert_eq!(array.values::<i16>().unwrap(), [1, 2, 3, 7, 7, 7]);
        assert!(matches!(array.values::<f64>(), Err(Error::Unsupported(_))));

        let span = |start, count, step| Span { start, count, step };
        let read = |spans: &[Span], bytes: usize| array.read(spans, &mut vec![0; bytes], 1);
        assert!(read(&[span(0, 2, 1), span(0, 2, 2)], 8).is_ok());
        let wrong: [(&[Span], usize); 6] = [
            (&[span(0, 2, 1)], 4),
            (&[span(0, 2, 1), span(1, 3, 1)], 12),
            (&[span(0, 3, 1), span(0, 3, 1)], 18),
            (&[span(0, 2, 1), span(0, 2, 0)], 8),
            (&[span(0, 2, 1), span(1, 2, usize::MAX)], 8),
            (&[span(0, 2, 1), span(0, 3, 1)], 10),
        ];
        for (spans, bytes) in wrong {
            let error = read(spans, bytes).unwrap_err();
            assert!(matches!(error, Error::Argument(_)), "{spans:?}: {error}");
        }
        let rows = |axes, rows: &[u64]| array.read_rows(axes, rows, &[], &mut vec![0; rows.len() * 2], 1);
        assert!(rows(2, &[5, 0]).is_ok());
        assert!(matches!(rows(2, &[6]), Err(Error::Argument(_))));
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
