//! Chunks of different sizes, which version 3 of Zarr calls a rectilinear grid.
//!
//! Where chunks with the same size along an axis follow each other, they are a run. A run of every axis is an array with
//! chunks of one size, so that a read or a write here is one of some of these parts each.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use bolide_base::lock::Lock;
use bolide_base::{Result, pool, slow};
use serde_json::{Value, json};

use crate::chunk::places;
use crate::error::{argument, damaged, unsupported};
use crate::write::Values;
use crate::{Along, Array, Span, ahead, ask_all};

/// The arrays of so many parts stay, with what they know of their chunks.
const MOST_PARTS: usize = 4096;

/// How long the chunks along an axis are, or the shards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Edges {
    /// All of them are as long as this, however long the axis is.
    Every(usize),
    /// A length, and how many chunks with that follow each other. The last ones can lie behind the end of the axis.
    Each(Vec<(usize, usize)>),
}

/// Chunks of the same length that follow each other on an axis.
#[derive(Clone, Debug)]
struct Run {
    /// The number of the first chunk.
    first: usize,
    /// The places of the axis.
    range: Range<usize>,
    /// How long each chunk is. The last one can reach over the end of the axis.
    size: usize,
}

pub struct Uneven {
    edges: Vec<Edges>,
    runs: Vec<Vec<Run>>,
    /// By the number of the run along each axis.
    parts: Lock<HashMap<Vec<usize>, Arc<Array>>>,
}

/// Ranges of an axis, one after the other.
type Ranges = Arc<Vec<Range<usize>>>;
/// Where some values are among all of them along an axis, and how many all are.
type Places = (Ranges, usize);

/// What a read needs of one part.
struct Piece {
    part: Arc<Array>,
    axes: usize,
    rows: Arc<Vec<u64>>,
    section: Vec<Span>,
    /// Where that belongs in the result.
    to: Vec<Places>,
}

/// The rows that lie in the same run of each of their axes.
#[derive(Default)]
struct Group {
    at: Vec<usize>,
    to: Ranges,
    rows: Arc<Vec<u64>>,
}

impl Edges {
    /// Chunks with these lengths, one after the other.
    pub fn each(lengths: impl IntoIterator<Item = usize>) -> Edges {
        Edges::of(lengths.into_iter().map(|length| (length, 1)))
    }

    fn of(runs: impl IntoIterator<Item = (usize, usize)>) -> Edges {
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for (size, count) in runs {
            match edges.last_mut() {
                Some(last) if last.0 == size => last.1 = last.1.saturating_add(count),
                _ => edges.push((size, count)),
            }
        }
        Edges::Each(edges)
    }

    fn parse(about: &Value) -> Result<Edges> {
        let number = |value: &Value| value.as_u64().and_then(|n| usize::try_from(n).ok()).filter(|&n| n > 0);
        let run = |value: &Value| match value.as_array().map(Vec::as_slice) {
            None => Some((number(value)?, 1)),
            Some([size, count]) => Some((number(size)?, number(count)?)),
            _ => None,
        };
        let edges = match about.as_array() {
            None => number(about).map(Edges::Every),
            Some(list) if list.is_empty() => None,
            Some(list) => list.iter().map(run).collect::<Option<Vec<_>>>().map(Edges::of),
        };
        edges.ok_or_else(|| damaged!("the chunks along an axis have lengths that are none"))
    }

    fn describe(&self) -> Value {
        match self {
            Edges::Every(size) => json!(size),
            Edges::Each(runs) => {
                runs.iter().map(|&(size, count)| if count == 1 { json!(size) } else { json!([size, count]) }).collect()
            }
        }
    }

    fn sizes(&self) -> impl Iterator<Item = usize> {
        let (every, each) = match self {
            Edges::Every(size) => (Some(*size), &[][..]),
            Edges::Each(runs) => (None, &**runs),
        };
        every.into_iter().chain(each.iter().map(|run| run.0))
    }

    /// The runs on an axis of this length, without what is behind its end, and where that is.
    fn runs(&self, length: usize) -> (Vec<Run>, usize) {
        let runs = match self {
            Edges::Every(size) => vec![Run { first: 0, range: 0..length, size: *size }],
            Edges::Each(runs) => {
                let (mut first, mut start) = (0, 0);
                let runs = runs.iter().map(|&(size, count)| {
                    let run = Run { first, range: start..size.saturating_mul(count).saturating_add(start), size };
                    (first, start) = (first.saturating_add(count), run.range.end);
                    run
                });
                runs.collect()
            }
        };
        let end = runs.last().map_or(0, |run| run.range.end);
        let inside = runs.into_iter().take_while(|run| run.range.start < length);
        (inside.map(|run| Run { range: run.range.start..run.range.end.min(length), ..run }).collect(), end)
    }

    /// Add a chunk if they do not reach the end of an axis with this length.
    fn longer(&self, length: usize) -> Edges {
        let end = self.runs(length).1;
        match self {
            Edges::Each(runs) if end < length => Edges::of(runs.iter().copied().chain([(length - end, 1)])),
            _ => self.clone(),
        }
    }
}

impl Run {
    fn is_cut(&self) -> bool {
        !self.range.len().is_multiple_of(self.size)
    }

    fn chunks(&self) -> usize {
        self.range.len().div_ceil(self.size)
    }
}

impl Uneven {
    /// For an array of this shape.
    pub fn new(edges: Vec<Edges>, shape: &[usize]) -> Result<Uneven> {
        if edges.len() != shape.len() || edges.iter().flat_map(Edges::sizes).any(|size| size == 0) {
            return Err(damaged!("chunks of {} axes and no length of 0 are needed for {shape:?}", shape.len()));
        }
        let along = |(edges, &length): (&Edges, &usize)| match edges.runs(length) {
            (_, end) if end < length => Err(damaged!("the chunks along an axis of {length} end at {end}")),
            (runs, _) => Ok(runs),
        };
        let runs = edges.iter().zip(shape).map(along).collect::<Result<_>>()?;
        Ok(Uneven { edges, runs, parts: Lock::default() })
    }

    /// `about` is the grid of a description.
    pub fn parse(about: &Value, shape: &[usize]) -> Result<Uneven> {
        let about = about.get("configuration").unwrap_or(&Value::Null);
        let kind = about.get("kind").and_then(Value::as_str);
        if kind != Some("inline") {
            return Err(unsupported!("the lengths of the chunks are written as {kind:?}"));
        }
        let edges = about.get("chunk_shapes").and_then(Value::as_array).into_iter().flatten().map(Edges::parse);
        Uneven::new(edges.collect::<Result<_>>()?, shape)
    }

    /// The grid as descriptions have it.
    pub fn describe(&self) -> Value {
        let shapes: Vec<_> = self.edges.iter().map(Edges::describe).collect();
        json!({"name": "rectilinear", "configuration": {"kind": "inline", "chunk_shapes": shapes}})
    }

    /// The same for an array of another shape. If that is longer than all chunks, there is one more.
    pub fn with_shape(&self, shape: &[usize]) -> Result<Uneven> {
        let edges = self.edges.iter().zip(shape).map(|(edges, &length)| edges.longer(length));
        Uneven::new(edges.collect(), shape)
    }

    /// The same for an array that has something else than the shape in another way.
    pub fn again(&self) -> Uneven {
        Uneven { edges: self.edges.clone(), runs: self.runs.clone(), parts: Lock::default() }
    }

    /// The length of the longest chunk along each axis.
    pub fn longest(&self) -> Vec<usize> {
        self.edges.iter().map(|edges| edges.sizes().max().unwrap_or(1)).collect()
    }

    /// Whether parts of this shape fill every chunk.
    pub fn is_filled_by(&self, parts: &[usize]) -> bool {
        let axes = self.edges.iter().zip(parts);
        parts.len() == self.edges.len()
            && axes.into_iter().all(|(edges, &part)| part > 0 && edges.sizes().all(|size| size.is_multiple_of(part)))
    }

    /// How many chunks the array has along each axis.
    pub fn counts(&self) -> Vec<usize> {
        self.runs.iter().map(|runs| runs.last().map_or(0, |run| run.first + run.chunks())).collect()
    }

    /// The length of every chunk along each axis, as far as it is inside of the array. If there are more than `most`,
    /// there is nothing.
    pub fn lengths(&self, most: usize) -> Option<Vec<Vec<usize>>> {
        if self.counts().into_iter().any(|count| count > most) {
            return None;
        }
        let of_run = |run: &Run| {
            let Run { range, size, .. } = run.clone();
            range.clone().step_by(size).map(move |start| size.min(range.end - start))
        };
        Some(self.runs.iter().map(|runs| runs.iter().flat_map(of_run).collect()).collect())
    }

    /// The run with a place that is inside of the axis.
    fn run_with(&self, axis: usize, place: usize) -> usize {
        self.runs[axis].partition_point(|run| run.range.end <= place)
    }

    /// The parts with these runs. `array` is the one that this belongs to.
    fn part(&self, array: &Array, at: &[usize]) -> Result<Arc<Array>> {
        if let Some(part) = self.parts.lock().get(at) {
            return Ok(part.clone());
        }
        let runs: Vec<_> = at.iter().zip(&self.runs).map(|(&i, runs)| &runs[i]).collect();
        let shape: Vec<_> = runs.iter().map(|run| run.range.len()).collect();
        let files: Vec<_> = runs.iter().map(|run| run.size).collect();
        let part = Arc::new(array.part(shape, &files, runs.iter().map(|run| run.first).collect())?);
        let mut parts = self.parts.lock();
        if parts.len() >= MOST_PARTS {
            parts.clear();
        }
        Ok(parts.entry(at.to_vec()).or_insert(part).clone())
    }

    /// All parts, one after the other.
    fn all<'a>(&'a self, array: &'a Array) -> impl Iterator<Item = (Vec<usize>, Result<Arc<Array>>)> + 'a {
        places(self.runs.iter().map(Vec::len).collect()).map(|at| {
            let part = self.part(array, &at);
            (at, part)
        })
    }

    /// The first parts, for somebody who asks for their chunks ahead.
    pub fn first(&self, array: &Array) -> Vec<Arc<Array>> {
        self.all(array).take(ahead::MOST).filter_map(|(_, part)| part.ok()).collect()
    }

    /// The parts with chunks that reach over the end of the array.
    pub fn cut<'a>(&'a self, array: &'a Array) -> impl Iterator<Item = Result<Arc<Array>>> + 'a {
        let is_cut = |at: &[usize]| at.iter().zip(&self.runs).any(|(&i, runs)| runs[i].is_cut());
        places(self.runs.iter().map(Vec::len).collect()).filter(move |at| is_cut(at)).map(|at| self.part(array, &at))
    }

    /// Put rows into groups, each with those of the same run along each of the first `axes` axes.
    fn groups(&self, array: &Array, axes: usize, rows: &[u64]) -> Vec<Group> {
        let mut groups = BTreeMap::<Vec<usize>, (Vec<Range<usize>>, Vec<u64>)>::new();
        let mut at = vec![0; axes];
        for (i, &row) in rows.iter().enumerate() {
            let (mut rest, mut inside, mut step) = (row as usize, 0, 1);
            for axis in (0..axes).rev() {
                let place = rest % array.shape[axis];
                rest /= array.shape[axis];
                at[axis] = self.run_with(axis, place);
                let range = &self.runs[axis][at[axis]].range;
                inside += (place - range.start) * step;
                step *= range.len();
            }
            if !groups.contains_key(&at) {
                groups.insert(at.clone(), Default::default());
            }
            if let Some((to, rows)) = groups.get_mut(&at) {
                add(to, i..i + 1);
                rows.push(inside as u64);
            }
        }
        let group = |(at, (to, rows))| Group { at, to: Arc::new(to), rows: Arc::new(rows) };
        let mut groups: Vec<_> = groups.into_iter().map(group).collect();
        groups.sort_by_key(|group| group.to.first().map(|range| range.start));
        groups
    }

    /// The runs that have something of a span along this axis: which of its places these are, and where they are there.
    fn along(&self, axis: usize, span: &Span) -> Vec<(usize, Range<usize>, Span)> {
        let Some(last) = span.count.checked_sub(1) else { return Vec::new() };
        let runs = self.run_with(axis, span.start)..=self.run_with(axis, span.start + last * span.step);
        let inside = runs.map(|i| {
            let (range, inner) = span.within(self.runs[axis][i].range.clone());
            (i, range, inner)
        });
        inside.filter(|(_, range, _)| !range.is_empty()).collect()
    }

    /// What a read of rows needs of each part. `is_split` says that each of them fills one range of the result, and that
    /// these follow each other.
    fn pieces<'a>(
        &'a self,
        array: &'a Array,
        axes: usize,
        rows: &[u64],
        section: &[Span],
    ) -> (impl Iterator<Item = Result<Piece>> + 'a, bool) {
        let groups = self.groups(array, axes, rows);
        let along: Vec<_> = section.iter().enumerate().map(|(i, span)| self.along(axes + i, span)).collect();
        let is_split = groups.iter().all(|group| group.to.len() == 1) && along.iter().all(|runs| runs.len() == 1);
        let grid: Vec<_> = [groups.len()].into_iter().chain(along.iter().map(Vec::len)).collect();
        let (rows, counts): (_, Vec<_>) = (rows.len(), section.iter().map(|span| span.count).collect());
        let pieces = places(grid).map(move |place| {
            let group = &groups[place[0]];
            let runs: Vec<_> = along.iter().zip(&place[1..]).map(|(runs, &i)| &runs[i]).collect();
            let at: Vec<_> = group.at.iter().copied().chain(runs.iter().map(|run| run.0)).collect();
            let to = runs.iter().zip(&counts).map(|(run, &count)| (Arc::new(vec![run.1.clone()]), count));
            Ok(Piece {
                part: self.part(array, &at)?,
                axes,
                rows: group.rows.clone(),
                section: runs.iter().map(|run| run.2).collect(),
                to: [(group.to.clone(), rows)].into_iter().chain(to).collect(),
            })
        });
        (pieces, is_split)
    }

    /// [`Array::read_rows`] for an array with such chunks. Everything is inside of it, and `out` has the right size, which
    /// is not 0.
    pub fn read(
        &self,
        array: &Array,
        axes: usize,
        rows: &[u64],
        section: &[Span],
        out: &mut [u8],
        threads: usize,
    ) -> Result<()> {
        let size = array.size()?;
        let (mut pieces, is_split) = self.pieces(array, axes, rows, section);
        // If the values of a part are all over the result, they cannot go there at once.
        let (mut rest, all) = if is_split { (out, Mutex::new(&mut [][..])) } else { (&mut [][..], Mutex::new(out)) };
        let window = window(array);
        loop {
            let some = pieces.by_ref().take(window).collect::<Result<Vec<_>>>()?;
            if some.is_empty() {
                return Ok(());
            }
            let _answers = ask_all(&some.iter().map(Piece::request).collect::<Vec<_>>());
            let with_memory = some.iter().map(|piece| {
                let bytes = if is_split { piece.count() * size } else { 0 };
                let (out, after) = std::mem::take(&mut rest).split_at_mut(bytes);
                rest = after;
                (piece, out)
            });
            let is_large = |(piece, _): &(&Piece, _)| piece.count() / piece.part.chunk_len() >= threads;
            share(with_memory.collect(), threads, is_large, |(piece, out), threads| {
                let (part, axes, rows, section) = piece.request();
                if is_split {
                    return part.read_rows(axes, rows, section, out, threads);
                }
                let mut values = vec![0; piece.count() * size];
                part.read_rows(axes, rows, section, &mut values, threads)?;
                let (mut out, mut values) = (all.lock().unwrap_or_else(PoisonError::into_inner), &*values);
                each(&piece.to, 0, &mut |range| {
                    let (some, after) = values.split_at(range.len() * size);
                    out[range.start * size..range.end * size].copy_from_slice(some);
                    values = after;
                });
                Ok(())
            })?;
        }
    }

    /// What the parts need for some rows, for somebody who asks for it ahead.
    pub fn requests(&self, array: &Array, axes: usize, rows: &[u64], section: &[Span]) -> Requests {
        Requests(self.pieces(array, axes, rows, section).0.take(ahead::MOST).filter_map(Result::ok).collect())
    }

    /// Text or bytes of any length at some places, which are inside of the array.
    pub fn any_length(&self, array: &Array, places: &[u64], threads: usize) -> Result<Vec<Vec<u8>>> {
        let groups = self.groups(array, array.shape.len(), places);
        let found = pool::map_each(groups, threads, |group| {
            Ok::<_, bolide_base::Error>((group.to, self.part(array, &group.at)?.any_length(&group.rows, 1)?))
        })?;
        let mut all = vec![Vec::new(); places.len()];
        for (to, values) in found {
            let to = to.iter().flat_map(Range::clone);
            to.zip(values).for_each(|(i, value)| all[i] = value);
        }
        Ok(all)
    }

    /// [`Array::write`] for an array with such chunks. There are as many values as `along` has places.
    pub fn write(&self, array: &Array, along: &[Along], values: &Values, threads: usize) -> Result<()> {
        along.iter().zip(&array.shape).try_for_each(|(along, &length)| along.check(length))?;
        let axes: Vec<_> = along.iter().enumerate().map(|(axis, along)| self.along_written(axis, along)).collect();
        let mut pieces = places(axes.iter().map(Vec::len).collect()).map(|place| {
            let runs: Vec<_> = axes.iter().zip(&place).map(|(runs, &i)| &runs[i]).collect();
            let from = runs.iter().zip(along).map(|(run, along)| (run.1.clone(), along.count()));
            let part = self.part(array, &runs.iter().map(|run| run.0).collect::<Vec<_>>())?;
            Ok((part, from.collect::<Vec<_>>(), runs.iter().map(|run| run.2.clone()).collect::<Vec<_>>()))
        });
        let window = window(array);
        loop {
            let some = pieces.by_ref().take(window).collect::<Result<Vec<_>>>()?;
            if some.is_empty() {
                return Ok(());
            }
            let count = |along: &[Along]| along.iter().map(Along::count).product::<usize>();
            let is_large = |(part, _, to): &(Arc<Array>, _, Vec<Along>)| count(to) / part.chunk_len() >= threads;
            share(some, threads, is_large, |(part, from, to), threads| match values {
                Values::Bytes(bytes) => {
                    let size = array.size()?;
                    let mut some = Vec::with_capacity(count(&to) * size);
                    each(&from, 0, &mut |range| some.extend_from_slice(&bytes[range.start * size..range.end * size]));
                    part.write(&to, &some, threads)
                }
                Values::AnyLength(values) => {
                    let mut some = Vec::with_capacity(count(&to));
                    each(&from, 0, &mut |range| some.extend_from_slice(&values[range]));
                    part.write_any_length(&to, &some, threads)
                }
            })?;
        }
    }

    /// The same as [`Uneven::along`] for a write.
    fn along_written(&self, axis: usize, along: &Along) -> Vec<(usize, Ranges, Along)> {
        let places = match along {
            Along::Span(span) => {
                let runs = self.along(axis, span).into_iter();
                return runs.map(|(i, range, inner)| (i, Arc::new(vec![range]), Along::Span(inner))).collect();
            }
            Along::List(places) => places,
        };
        let mut runs = BTreeMap::<usize, (Vec<Range<usize>>, Vec<u64>)>::new();
        for (i, &place) in places.iter().enumerate() {
            let run = self.run_with(axis, place as usize);
            let (from, to) = runs.entry(run).or_default();
            add(from, i..i + 1);
            to.push(place - self.runs[axis][run].range.start as u64);
        }
        runs.into_iter().map(|(i, (from, to))| (i, Arc::new(from), Along::List(to))).collect()
    }
}

impl fmt::Debug for Uneven {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.edges.fmt(f)
    }
}

/// What several parts need, for [`ask_all`].
pub struct Requests(Vec<Piece>);

impl Requests {
    pub fn each(&self) -> impl Iterator<Item = (&Array, usize, &[u64], &[Span])> {
        self.0.iter().map(Piece::request)
    }
}

impl Piece {
    fn request(&self) -> (&Array, usize, &[u64], &[Span]) {
        (&self.part, self.axes, &self.rows, &self.section)
    }

    fn count(&self) -> usize {
        self.rows.len() * self.section.iter().map(|span| span.count).product::<usize>()
    }
}

/// So many parts are read or written before the next ones are looked for.
fn window(array: &Array) -> usize {
    if array.is_far() { ahead::window(array.stored * array.chunk_len()) } else { MOST_PARTS / 4 }
}

/// Let all threads work on every large part, and one thread on each of the others.
fn share<T: Send>(
    parts: Vec<T>,
    threads: usize,
    is_large: impl Fn(&T) -> bool,
    work: impl Fn(T, usize) -> Result<()> + Sync,
) -> Result<()> {
    let is_alone = parts.len() == 1;
    let (large, small): (Vec<_>, Vec<_>) = parts.into_iter().partition(|part| is_alone || is_large(part));
    large.into_iter().try_for_each(|part| work(part, threads))?;
    slow::run_each(small, threads, |part| work(part, 1))
}

/// Add a range to others, which become longer if it follows the last one.
fn add(ranges: &mut Vec<Range<usize>>, range: Range<usize>) {
    match ranges.last_mut() {
        Some(last) if last.end == range.start => last.end = range.end,
        _ => ranges.push(range),
    }
}

/// Call `act` with the ranges of all values that lie at these places of each axis. `start` is the first value of all.
fn each(axes: &[Places], start: usize, act: &mut impl FnMut(Range<usize>)) {
    let Some(((ranges, _), rest)) = axes.split_first() else { return act(start..start + 1) };
    let step = rest.iter().map(|axis| axis.1).product::<usize>();
    let is_whole = rest.iter().all(|(ranges, count)| matches!(&***ranges, [range] if range.len() == *count));
    for range in ranges.iter() {
        if is_whole {
            act(start + range.start * step..start + range.end * step);
        } else {
            range.clone().for_each(|i| each(rest, start + i * step, act));
        }
    }
}

/// Chunks of these lengths for a new array of this shape. If they do not fit, it is the caller who is wrong, and no file.
pub fn check(edges: &[Edges], shape: &[usize]) -> Result<Uneven> {
    let made = Uneven::new(edges.to_vec(), shape);
    made.map_err(|error| argument!("chunks of these lengths do not fit an array of {shape:?}: {error}"))
}
