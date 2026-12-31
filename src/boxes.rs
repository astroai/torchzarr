//! Many boxes of the same size, such as random crops for a training, and parts of several arrays at once.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, PoisonError};

use bolide_base::{Result, pool, slow};
use bolide_far::Asked;

use crate::codec::Codec;
use crate::error::argument;
use crate::read::chunks_of;
use crate::uneven::Requests;
use crate::{Array, Span, ahead};

/// The chunks that a box needs, where it is, and the memory for it.
type Job<'a> = (Vec<Vec<usize>>, &'a [Span], &'a mut [u8]);

impl Array {
    /// Read boxes of the shape `size`, one after the other into `out`. Each begins at one of these places.
    pub fn read_boxes(&self, starts: &[Vec<usize>], size: &[usize], out: &mut [u8], threads: usize) -> Result<()> {
        let spans_of = |start: &Vec<usize>| -> Vec<Span> {
            let axes = start.iter().zip(size);
            axes.map(|(&start, &count)| Span { start, count, step: 1 }).collect()
        };
        let bytes = self.size()? * size.iter().product::<usize>();
        if starts.iter().any(|start| start.len() != size.len()) || out.len() != starts.len() * bytes {
            let text = format!("{} boxes of the shape {size:?} do not fit into {} bytes", starts.len(), out.len());
            return Err(argument!("{}: {text}", self.path().display()));
        }
        let boxes: Vec<_> = starts.iter().map(spans_of).collect();
        boxes.iter().try_for_each(|spans| self.check(0, spans))?;
        if bytes == 0 {
            return Ok(());
        }
        if self.uneven.is_some() {
            let all = boxes.iter().zip(out.chunks_mut(bytes)).collect();
            return slow::run_each(all, threads.min(pool::available()).max(1), |(spans, out)| self.read(spans, out, 1));
        }
        // Boxes from the same chunks follow each other, so that a server is asked once for them.
        let mut jobs: Vec<_> = boxes
            .iter()
            .zip(out.chunks_mut(bytes))
            .map(|(spans, out)| (chunks_of(spans, self.chunks()), &**spans, out))
            .collect();
        jobs.sort_by(|a, b| a.0.cmp(&b.0));
        let threads = threads.min(pool::available()).max(1);
        let Some(far) = &self.far else { return self.read_jobs(jobs, threads) };
        // A server gets the questions of many boxes at once. The answers stay for as long as these boxes need them.
        let window = ahead::window(self.stored * self.chunk_len());
        let mut jobs = jobs.into_iter().peekable();
        while jobs.peek().is_some() {
            let (mut some, mut places) = (Vec::new(), BTreeSet::new());
            // Many boxes can need the same few chunks, and these are only unpacked once if the boxes stay together.
            while let Some(job) =
                jobs.next_if(|job| places.len() < window || job.0.iter().all(|at| places.contains(at)))
            {
                places.extend(job.0.iter().cloned());
                some.push(job);
            }
            let places: Vec<_> = places.into_iter().filter(|place| !self.is_here(place)).collect();
            // Tables may not stay in memory, and nothing else says which shards are not there.
            let _tables = self.ask_tables(far, &places);
            let _answers = self.ask_for(far, &places, &self.opened())?;
            self.read_jobs(some, threads)?;
        }
        Ok(())
    }

    /// Read some boxes, and unpack no chunk twice for them.
    fn read_jobs(&self, jobs: Vec<Job>, threads: usize) -> Result<()> {
        // Without a codec, nothing has to be unpacked, and a read finds the values of each box in the file.
        let is_plain = self.codecs.codec == Codec::Nothing && self.codecs.part_bytes().is_some();
        let mut wanted = BTreeMap::<usize, usize>::new();
        for place in jobs.iter().flat_map(|job| &job.0) {
            *wanted.entry(self.number(place)).or_default() += 1;
        }
        let is_alone = |job: &Job| is_plain || job.0.iter().all(|place| wanted[&self.number(place)] == 1);
        let (alone, others): (Vec<_>, Vec<_>) = jobs.into_iter().partition(is_alone);
        if alone.len() < threads {
            alone.into_iter().try_for_each(|(_, spans, out)| self.read(spans, out, threads))?;
        } else {
            // For as long as a disk or a network lets them wait, more threads help.
            slow::run_each(alone, threads, |(_, spans, out)| self.read(spans, out, 1))?;
        }
        // The boxes that need each chunk. Threads with different chunks can have values for the same box.
        let mut chunks = BTreeMap::<Vec<usize>, Vec<_>>::new();
        let others: Vec<_> = others.into_iter().map(|(places, spans, out)| (places, spans, Mutex::new(out))).collect();
        for (places, spans, out) in &others {
            places.iter().for_each(|place| chunks.entry(place.clone()).or_default().push((*spans, out)));
        }
        if chunks.len() < threads && self.codecs.part_bytes().is_some() {
            chunks.into_iter().try_for_each(|(place, boxes)| self.read_together(&place, &boxes, threads))?;
        } else {
            slow::run_each(chunks.into_iter().collect(), threads, |(place, boxes)| {
                self.read_together(&place, &boxes, 1)
            })?;
        }
        for (_, _, out) in others {
            let out = out.into_inner().unwrap_or_else(PoisonError::into_inner);
            self.form.swap(out);
            self.form.tidy(out);
        }
        Ok(())
    }

    /// Whether a chunk from a server is here already, or at least a part of it.
    pub(crate) fn is_here(&self, place: &[usize]) -> bool {
        let (number, version) = (self.number(place), self.opened().version);
        self.kept.has((number, 0)) || self.kept.packed(number, version).is_some()
    }
}

/// Ask for what rows of several arrays need, as [`Array::ask_rows`] does for one: the array, the number of the first axes
/// that the rows are for, the rows, and a span of every other axis. Whoever reads them has to keep the answers until then.
pub fn ask_all(parts: &[(&Array, usize, &[u64], &[Span])]) -> Vec<Asked> {
    // If the chunks have different sizes, some of them are an array each.
    let uneven = parts.iter().filter_map(|&(array, axes, rows, section)| {
        array.check_rows(axes, rows, section).ok()?;
        Some(array.uneven.as_ref()?.requests(array, axes, rows, section))
    });
    let uneven: Vec<_> = uneven.collect();
    let parts = parts.iter().copied().filter(|part| part.0.uneven.is_none());
    let parts: Vec<_> = parts.chain(uneven.iter().flat_map(Requests::each)).collect();
    let far = parts.iter().filter_map(|&(array, axes, rows, section)| {
        let far = array.far.as_ref()?;
        Some((array, far, array.places_ahead(axes, rows, section, parts.len())))
    });
    let far: Vec<_> = far.collect();
    if far.is_empty() {
        return parts.iter().flat_map(|&(array, axes, rows, section)| array.ask_rows(axes, rows, section)).collect();
    }
    // Only the tables of shards say where the chunks are. Those of all arrays are on their way before anybody waits.
    let mut asked: Vec<_> = far.iter().flat_map(|(array, far, places)| array.ask_tables(far, places)).collect();
    let chunks = far.iter().map(|(array, far, places)| array.ask_for(far, places, &array.opened()));
    asked.extend(chunks.flat_map(Result::unwrap_or_default).flatten());
    asked
}
