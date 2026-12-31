//! What a read needs from a server: it asks for many chunks before it needs them, and never for all of a large array.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use bolide_base::Result;
use bolide_far::{Asked, Part, Wanted};

use crate::Array;
use crate::chunk::{Chunk, Opened};
use crate::far::Files;

/// Chunks of so many bytes are on their way at the same time, as far as those are known.
const BYTES: usize = 256 << 20;
/// But no fewer of them than this, and no more. A server answers the first question no later if there are many.
const FEWEST: usize = 4;
pub const MOST: usize = 128;
/// So many tables of shards are asked for at the same time. Mostly there are fewer.
const TABLES: usize = 1024;

/// The chunks that one read needs, in about the order in which it needs them.
pub struct Ahead {
    /// Of these, as many are on their way.
    window: usize,
    chunks: Mutex<Chunks>,
}

struct Chunks {
    /// The places of those that nobody has asked for yet.
    waiting: VecDeque<Vec<usize>>,
    /// The answers that nobody has taken yet, by the numbers of the chunks. Some chunks do not exist.
    asked: HashMap<usize, Option<Asked>>,
}

/// About how many chunks should be on their way if they have so many bytes each.
pub fn window(chunk_bytes: usize) -> usize {
    (BYTES / chunk_bytes.max(1)).clamp(FEWEST, MOST)
}

impl Ahead {
    pub fn new(places: Vec<Vec<usize>>, window: usize) -> Ahead {
        let chunks = Chunks { waiting: places.into(), asked: HashMap::new() };
        Ahead { window, chunks: Mutex::new(chunks) }
    }

    /// The answer for a chunk, if it is one of these.
    fn take(&self, array: &Array, far: &Files, number: usize, opened: &Opened) -> Result<Option<Option<Asked>>> {
        let mut chunks = self.chunks.lock().unwrap_or_else(PoisonError::into_inner);
        let more = |chunks: &mut Chunks| {
            let count = self.window.saturating_sub(chunks.asked.len()).max(1);
            let count = count.min(chunks.waiting.len());
            let places: Vec<_> = chunks.waiting.drain(..count).collect();
            let numbers = places.iter().map(|place| array.number(place));
            chunks.asked.extend(numbers.zip(array.ask_for(far, &places, opened)?));
            Ok::<_, bolide_base::Error>(())
        };
        while !chunks.asked.contains_key(&number) && !chunks.waiting.is_empty() {
            more(&mut chunks)?;
        }
        let answer = chunks.asked.remove(&number);
        // Not after each chunk, so that chunks that are neighbours in a file can come together.
        if 2 * chunks.asked.len() <= self.window && !chunks.waiting.is_empty() {
            more(&mut chunks)?;
        }
        Ok(answer)
    }
}

impl Array {
    /// Ask a server for chunks. There is no answer for those that nobody wrote, as far as that is known.
    pub(crate) fn ask_for(&self, far: &Files, places: &[Vec<usize>], opened: &Opened) -> Result<Vec<Option<Asked>>> {
        self.find_shards(far, places, opened)?;
        let wanted = places.iter().map(|place| self.wanted(far, place, opened));
        let wanted: Vec<_> = wanted.collect::<Result<_>>()?;
        let mut asked = far.ask(&wanted.iter().flatten().cloned().collect::<Vec<_>>())?.into_iter();
        Ok(wanted.iter().map(|wanted| wanted.as_ref().and_then(|_| asked.next())).collect())
    }

    /// Ask for the tables of the shards with these chunks, as far as nobody knows them.
    pub(crate) fn ask_tables(&self, far: &Files, places: &[Vec<usize>]) -> Vec<Asked> {
        let Some(shards) = &self.shards else { return Vec::new() };
        let (mut wanted, mut seen) = (Vec::new(), HashSet::new());
        for (shard, _) in places.iter().map(|place| shards.split(place)) {
            let number = shards.number(&shard);
            if seen.insert(number) && shards.known(number, far.version()).is_none() {
                wanted.push(far.wanted(&self.path_named(&shard), shards.place_of_table()));
            }
        }
        far.ask(&wanted).unwrap_or_default()
    }

    /// Get the tables of the shards with these chunks.
    pub(crate) fn find_shards(&self, far: &Files, places: &[Vec<usize>], opened: &Opened) -> Result<()> {
        let Some(shards) = &self.shards else { return Ok(()) };
        let (mut missing, mut seen) = (Vec::new(), HashSet::new());
        for place in places {
            let (shard, _) = shards.split(place);
            let number = shards.number(&shard);
            if opened.get(number).is_some() || !seen.insert(number) {
                continue;
            }
            match shards.known(number, opened.version) {
                Some(shard) => opened.insert(number, Some(Arc::new(shard))),
                None => missing.push((number, self.path_named(&shard))),
            }
        }
        for some in missing.chunks(TABLES) {
            let wanted = some.iter().map(|(_, path)| far.wanted(path, shards.place_of_table()));
            let asked = far.ask(&wanted.collect::<Vec<_>>())?;
            for ((number, path), asked) in some.iter().zip(asked) {
                let shard = asked.wait().and_then(|table| {
                    let shard = table.map(|table| shards.received(*number, table.get(), opened.version));
                    shard.transpose()
                });
                let shard = shard.map_err(|error| error.at(path.display()))?;
                opened.insert(*number, shard.map(Arc::new));
            }
        }
        Ok(())
    }

    /// What to ask for to get a chunk, if somebody wrote it. Its shard is known.
    fn wanted(&self, far: &Files, place: &[usize], opened: &Opened) -> Result<Option<Wanted>> {
        let path = self.path_of(place);
        let Some(shards) = &self.shards else {
            return Ok(Some(far.wanted(&path, Part::Whole(self.most_bytes() as u64))));
        };
        let (shard, chunk) = shards.split(place);
        let Some(shard) = opened.get(shards.number(&shard)).flatten() else {
            return Ok(None);
        };
        let bytes = shard.place(chunk).map_err(|error| error.at(path.display()))?;
        let Some(bytes) = bytes else { return Ok(None) };
        self.check_size(bytes.end - bytes.start, &path)?;
        Ok(Some(far.wanted(&path, Part::Between(bytes.start, bytes.end))))
    }

    /// A chunk from a server, if somebody wrote it. The read that wants it may have asked for it already.
    pub(crate) fn chunk_from_afar(&self, far: &Files, place: &[usize], opened: &Opened) -> Result<Option<Chunk>> {
        let (number, path) = (self.number(place), self.path_of(place));
        if let Some(bytes) = self.kept.packed(number, opened.version) {
            return Ok(Some(Chunk::from_afar(bytes, path, opened.version)));
        }
        let ahead = opened.ahead.as_ref();
        let asked = ahead.map(|ahead| ahead.take(self, far, number, opened)).transpose()?;
        let asked = match asked.flatten() {
            Some(asked) => asked,
            None => self.ask_for(far, &[place.to_vec()], opened)?.pop().flatten(),
        };
        let Some(asked) = asked else { return Ok(None) };
        let bytes = asked.wait().map_err(|error| error.at(path.display()))?;
        Ok(bytes.map(|bytes| Chunk::from_afar(bytes, path, opened.version)))
    }
}
