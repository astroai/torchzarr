//! Many boxes of the same size, such as random crops for a training, and parts of several arrays at once.

use bolide_base::{Result, pool, slow};
use bolide_far::Asked;

use crate::error::argument;
use crate::read::chunks_of;
use crate::uneven::Requests;
use crate::{Array, Span, ahead};

/// The chunks that a box needs, where it is, and the memory for it.
type Job<'a> = (Vec<Vec<usize>>, &'a Vec<Span>, &'a mut [u8]);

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
        // Boxes from the same chunks follow each other, so that what is unpacked for one can serve the next.
        let mut jobs: Vec<_> = boxes
            .iter()
            .zip(out.chunks_mut(bytes))
            .map(|(spans, out)| (chunks_of(spans, self.chunks()), spans, out))
            .collect();
        jobs.sort_by(|a, b| a.0.cmp(&b.0));
        let threads = threads.min(pool::available()).max(1);
        let read = |jobs: Vec<Job>| {
            if jobs.len() < threads {
                return jobs.into_iter().try_for_each(|(_, spans, out)| self.read(spans, out, threads));
            }
            // But no thread gets so many that the others have nothing to do.
            let most = jobs.len().div_ceil(threads);
            let mut groups: Vec<Vec<Job>> = Vec::new();
            for job in jobs {
                match groups.last_mut() {
                    Some(group) if group.len() < most && group[0].0 == job.0 => group.push(job),
                    _ => groups.push(vec![job]),
                }
            }
            // For as long as a disk or a network lets them wait, more threads help.
            slow::run_each(groups, threads, |group| {
                group.into_iter().try_for_each(|(_, spans, out)| self.read(spans, out, 1))
            })
        };
        let Some(far) = &self.far else { return read(jobs) };
        // A server gets the questions of many boxes at once. The answers stay for as long as these boxes need them.
        let window = ahead::window(self.stored * self.chunk_len());
        let mut jobs = jobs.into_iter().peekable();
        while jobs.peek().is_some() {
            let (mut some, mut places) = (Vec::new(), Vec::new());
            while let Some(job) = jobs.next_if(|_| places.len() < window) {
                places.extend(job.0.iter().cloned());
                some.push(job);
            }
            places.sort_unstable();
            places.dedup();
            places.retain(|place| !self.is_here(place));
            let _answers = self.ask_for(far, &places, &self.opened())?;
            read(some)?;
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
    let _tables: Vec<_> = far.iter().map(|(array, far, places)| array.ask_tables(far, places)).collect();
    let asked = far.iter().map(|(array, far, places)| array.ask_for(far, places, &array.opened()));
    asked.flat_map(Result::unwrap_or_default).flatten().collect()
}
