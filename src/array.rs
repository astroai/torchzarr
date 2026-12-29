//! Descriptions of arrays: shapes, chunks, types and names of the axes.

use std::iter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::steady::steady;
use bolide_base::{DType, Error, Result};
use serde_json::Value;

use crate::Map;
use crate::chunk::{Chunk, Opened, Shards};
use crate::codec::{Codecs, Desk, Room};
use crate::error::{damaged, unsupported};
use crate::far::Files;
use crate::kept::Kept;
use crate::kind::{self, Kind};
use crate::read::Span;

/// Neither more bytes nor more pieces of text than these are the names of something.
const LONGEST_TEXT: usize = 1 << 26;
const MOST_TEXTS: usize = 1 << 23;

#[derive(Clone, Debug)]
pub struct Array {
    path: PathBuf,
    pub shape: Vec<usize>,
    pub kind: Kind,
    /// If the numbers are times or durations, what these are, such as `datetime64[ns]`.
    pub time: Option<String>,
    /// The names of the axes, if the file has them.
    pub dimensions: Vec<String>,
    pub attributes: Map,
    /// The shape of every chunk. Those at the ends of the axes reach over them.
    pub(crate) chunks: Vec<usize>,
    /// If files have many chunks each.
    pub(crate) shards: Option<Arc<Shards>>,
    /// What stands in front of the numbers of a chunk in the name of its file, and between them.
    prefix: &'static str,
    separator: char,
    pub(crate) codecs: Codecs,
    /// The bytes of one value in chunks that nobody wrote.
    pub(crate) fill: Vec<u8>,
    /// Whether the file says so, or only we do.
    has_fill: bool,
    pub(crate) kept: Arc<Kept>,
    /// The store that has it, if it is not on a disk.
    pub(crate) far: Option<Arc<Files>>,
}

impl Array {
    pub(crate) fn version_2(path: &Path, about: &Value, attributes: Map) -> Result<Array> {
        let (whole, time) = times(about.get("dtype"));
        let name = whole.as_ref().or(about.get("dtype")).and_then(Value::as_str);
        let name = name.ok_or_else(|| unsupported!("the values have the type {:?}", about.get("dtype")))?;
        let (kind, is_swapped) = Kind::version_2(name)?;
        // The way in which text of any length is written counts as a filter.
        let filters = about.get("filters").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default();
        let is_text = |filter: &Value| filter.get("id").and_then(Value::as_str) == Some("vlen-utf8");
        let filters = match (kind, filters) {
            (Kind::Text, [filter]) if is_text(filter) => &[],
            (Kind::Text, _) => return Err(unsupported!("the array holds objects of Python")),
            _ => filters,
        };
        let shape = lengths(about.get("shape"))?;
        let is_reversed = about.get("order").and_then(Value::as_str) == Some("F");
        let codecs = Codecs::version_2(filters, about.get("compressor"), shape.len(), is_reversed, is_swapped)?;
        let dimensions = attributes.get("_ARRAY_DIMENSIONS").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape,
            kind,
            time,
            dimensions: dimensions.map(|names| texts(names)).unwrap_or_default(),
            attributes,
            chunks: lengths(about.get("chunks"))?,
            shards: None,
            prefix: "",
            separator: match about.get("dimension_separator").and_then(Value::as_str) {
                Some("/") => '/',
                _ => '.',
            },
            codecs,
            has_fill: about.get("fill_value").is_some_and(|value| !value.is_null()),
            fill: kind.fill(about.get("fill_value").unwrap_or(&Value::Null))?,
            kept: Arc::default(),
            far: None,
        }
        .checked()
    }

    pub(crate) fn version_3(path: &Path, about: &Value) -> Result<Array> {
        let grid = about.pointer("/chunk_grid/name").and_then(Value::as_str);
        if grid != Some("regular") {
            return Err(unsupported!("the chunks lie in the grid {grid:?}"));
        }
        let has_transformers = |list: &Vec<Value>| !list.is_empty();
        if about.get("storage_transformers").and_then(Value::as_array).is_some_and(has_transformers) {
            return Err(unsupported!("chunks are stored in a way of their own"));
        }
        let (whole, time) = times(about.get("data_type"));
        let kind = Kind::version_3(whole.as_ref().or(about.get("data_type")).unwrap_or(&Value::Null))?;
        let shape = lengths(about.get("shape"))?;
        let mut chunks = lengths(about.pointer("/chunk_grid/configuration/chunk_shape"))?;
        let mut codecs = list(about.get("codecs"));
        let mut shards = None;
        if let [shard] = codecs
            && shard.get("name").and_then(Value::as_str) == Some("sharding_indexed")
        {
            let about = shard.get("configuration").unwrap_or(&Value::Null);
            let inner = lengths(about.get("chunk_shape"))?;
            shards = Some(Arc::new(Shards::new(about, &shape, &chunks, &inner)?));
            (chunks, codecs) = (inner, list(about.get("codecs")));
        }
        let codecs = Codecs::version_3(codecs, shape.len())?;
        if kind == Kind::Text && (codecs.order.is_some() || codecs.shuffled.is_some()) {
            return Err(unsupported!("text of any length has its axes or bytes in another order"));
        }
        let keys = about.get("chunk_key_encoding");
        let separator = keys.and_then(|keys| keys.pointer("/configuration/separator")?.as_str());
        let (prefix, separator) = match (keys.and_then(|keys| keys.get("name")?.as_str()), separator) {
            (Some("default") | None, Some("/") | None) => ("c/", '/'),
            (Some("default") | None, Some(".")) => ("c.", '.'),
            (Some("v2"), Some("/")) => ("", '/'),
            (Some("v2"), Some(".") | None) => ("", '.'),
            _ => return Err(unsupported!("the files of chunks have other names")),
        };
        let names = about.get("dimension_names").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape,
            kind,
            time,
            dimensions: names.map(|names| texts(names)).unwrap_or_default(),
            attributes: about.get("attributes").and_then(Value::as_object).cloned().unwrap_or_default(),
            chunks,
            shards,
            prefix,
            separator,
            codecs,
            has_fill: about.get("fill_value").is_some_and(|value| !value.is_null()),
            fill: kind.fill(about.get("fill_value").unwrap_or(&Value::Null))?,
            kept: Arc::default(),
            far: None,
        }
        .checked()
    }

    /// Refuse what no file can have, and give the empty value the order of bytes that all others have.
    fn checked(mut self) -> Result<Array> {
        let volume = |shape: &[usize]| {
            let size = self.kind.size().unwrap_or(1);
            let volume = shape.iter().try_fold(size, |all, &n| all.checked_mul(n));
            volume.filter(|&volume| volume <= isize::MAX as usize)
        };
        if self.chunks.len() != self.shape.len() || self.chunks.contains(&0) {
            return Err(damaged!("chunks of {:?} do not fill {:?}", self.chunks, self.shape));
        }
        if volume(&self.shape).is_none() || volume(&self.chunks).is_none() {
            return Err(damaged!("no array has {:?} values in chunks of {:?}", self.shape, self.chunks));
        }
        if self.codecs.is_swapped {
            self.fill.chunks_mut(self.kind.unit()).for_each(<[u8]>::reverse);
        }
        Ok(self)
    }

    pub(crate) fn in_store(self, far: Option<&Arc<Files>>) -> Array {
        Array { far: far.cloned(), ..self }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether it is in a store that is not on a disk.
    pub fn is_far(&self) -> bool {
        self.far.is_some()
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The shape of a chunk, which is the smallest part that can be unpacked, apart from the blocks of Blosc.
    pub fn chunks(&self) -> &[usize] {
        &self.chunks
    }

    /// The shape of the part that is one file, if that has several chunks.
    pub fn shards(&self) -> Option<Vec<usize>> {
        let shards = self.shards.as_ref()?;
        Some(shards.counts().iter().zip(&self.chunks).map(|(count, chunk)| count * chunk).collect())
    }

    /// The bytes of the number that chunks have which nobody wrote, if the file names one. Often it also stands for a
    /// number that is missing.
    pub fn fill(&self) -> Option<Vec<u8>> {
        let mut fill = self.fill.clone();
        if self.codecs.is_swapped {
            fill.chunks_mut(self.kind.unit()).for_each(<[u8]>::reverse);
        }
        self.has_fill.then_some(fill)
    }

    /// The type of the numbers. Text has none.
    pub fn dtype(&self) -> Result<DType> {
        self.kind.dtype().map_err(|error| error.at(self.path.display()))
    }

    /// Bytes of a value, for arrays of anything but text of any length.
    pub(crate) fn size(&self) -> Result<usize> {
        let size = self.kind.size();
        size.ok_or_else(|| unsupported!("{}: the values have no fixed size", self.path.display()))
    }

    /// Where the file with a chunk is, if somebody wrote it.
    pub(crate) fn path_of(&self, place: &[usize]) -> PathBuf {
        match &self.shards {
            Some(shards) => self.path_named(&shards.split(place).0),
            None => self.path_named(place),
        }
    }

    /// How many chunks there are along each axis.
    fn grid(&self) -> impl Iterator<Item = usize> {
        let axes = self.shape.iter().zip(&self.chunks);
        axes.map(|(length, chunk)| length.div_ceil(*chunk))
    }

    /// The number of a chunk among all of them.
    pub(crate) fn number(&self, place: &[usize]) -> usize {
        let places = place.iter().zip(self.grid());
        places.fold(0, |number, (i, count)| number * count + i)
    }

    /// The places of all chunks, in the order of their numbers.
    pub(crate) fn places(&self) -> impl Iterator<Item = Vec<usize>> {
        let grid: Vec<_> = self.grid().collect();
        let count = grid.iter().product::<usize>();
        let first = (count > 0).then(|| vec![0; grid.len()]);
        let following = move |place: &Vec<usize>| {
            let mut place = place.clone();
            next(&mut place, &grid);
            Some(place)
        };
        iter::successors(first, following).take(count)
    }

    pub(crate) fn path_named(&self, numbers: &[usize]) -> PathBuf {
        let mut name = self.prefix.to_owned();
        for (i, number) in numbers.iter().enumerate() {
            if i > 0 {
                name.push(self.separator);
            }
            name.push_str(&number.to_string());
        }
        if numbers.is_empty() {
            // An array without axes has one chunk.
            name = if self.prefix.is_empty() { "0".into() } else { "c".into() };
        }
        self.path.join(name)
    }

    /// Let go of what is open of the file with this chunk, because it may have changed.
    pub(crate) fn forget(&self, place: &[usize], opened: &Opened) {
        if let Some(shards) = &self.shards {
            opened.forget(shards.number(&shards.split(place).0));
        }
    }

    /// Where the bytes of a chunk are, if somebody wrote it. What one read has `opened` stays open for its other chunks.
    pub(crate) fn chunk(&self, place: &[usize], opened: &Opened) -> Result<Option<Chunk>> {
        let chunk = match (&self.far, &self.shards) {
            (Some(far), _) => self.chunk_from_afar(far, place, opened)?,
            (None, Some(shards)) => {
                let (shard, chunk) = shards.split(place);
                let number = shards.number(&shard);
                let shard = opened.shard(number, || shards.open(number, &self.path_named(&shard)))?;
                shard.map(|shard| shard.chunk(chunk)).transpose()?.flatten()
            }
            (None, None) => Chunk::open(&self.path_named(place))?,
        };
        if let Some(chunk) = &chunk {
            self.check_size(chunk.size(), chunk.path())?;
        }
        Ok(chunk)
    }

    /// No chunk that is right has more bytes in its file than this.
    pub(crate) fn most_bytes(&self) -> usize {
        match self.kind.size() {
            // A chunk that does not get shorter is still not much longer than its values.
            Some(size) => {
                let bytes = size * self.chunks.iter().product::<usize>();
                bytes.saturating_add(bytes / 8 + (1 << 16))
            }
            None => LONGEST_TEXT,
        }
    }

    pub(crate) fn check_size(&self, bytes: u64, path: &Path) -> Result<()> {
        match bytes > self.most_bytes() as u64 {
            true => Err(damaged!("{}: this chunk is too long", path.display())),
            false => Ok(()),
        }
    }

    /// All text of a small array.
    pub fn texts(&self) -> Result<Vec<String>> {
        let runs = self.runs_of_text()?.into_iter();
        Ok(runs.flat_map(|(text, count)| iter::repeat_n(text, count)).collect())
    }

    /// The same for text that mostly comes many times in a row, such as the scan of each time: every text once, and how
    /// often it comes.
    pub fn runs_of_text(&self) -> Result<Vec<(String, usize)>> {
        self.read_texts().map_err(|error| error.at(self.path.display()))
    }

    fn read_texts(&self) -> Result<Vec<(String, usize)>> {
        let size = match self.kind {
            Kind::Letters(letters) => 4 * letters,
            Kind::Bytes(size) => size,
            Kind::Text => {
                let texts = self.read_texts_of_any_length()?;
                let runs = texts.chunk_by(|a, b| a == b);
                return Ok(runs.map(|same| (same[0].clone(), same.len())).collect());
            }
            Kind::Number(dtype) => return Err(unsupported!("these are numbers of the type {}", dtype.name())),
        };
        if self.len() > LONGEST_TEXT / size {
            return Err(unsupported!("there are {} pieces of text", self.len()));
        }
        let mut bytes = vec![0; self.len() * size];
        self.read(&Span::whole(&self.shape), &mut bytes, 1)?;
        let text = |bytes: &[u8]| match self.kind {
            Kind::Letters(_) => {
                let letters = bytes.as_chunks().0.iter().map(|&letter| u32::from_ne_bytes(letter));
                let letters = letters.take_while(|&letter| letter != 0);
                letters.map(|letter| char::from_u32(letter).unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
            }
            _ => {
                let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(size);
                String::from_utf8_lossy(&bytes[..end]).into_owned()
            }
        };
        let (mut runs, mut last): (Vec<(String, usize)>, &[u8]) = (Vec::new(), &[]);
        for bytes in bytes.chunks_exact(size) {
            match runs.last_mut() {
                Some(run) if bytes == last => run.1 += 1,
                _ => runs.push((text(bytes), 1)),
            }
            last = bytes;
        }
        Ok(runs)
    }

    fn read_texts_of_any_length(&self) -> Result<Vec<String>> {
        if self.len() > MOST_TEXTS {
            return Err(unsupported!("there are {} pieces of text", self.len()));
        }
        let empty = String::from_utf8_lossy(&self.fill).into_owned();
        let (mut texts, opened) = (vec![empty; self.len()], Opened::default());
        for place in self.places() {
            if let Some(found) = self.read_chunk_of_text(&place, &opened)? {
                // Chunks reach over the ends of the axes.
                let rest = place.iter().zip(&self.chunks).zip(&self.shape);
                let wanted = rest.map(|((place, chunk), length)| (length - place * chunk).min(*chunk));
                let (mut wanted, mut inside) = (wanted.product::<usize>(), vec![0; self.shape.len()]);
                for text in found {
                    let axes = || place.iter().zip(&self.chunks).zip(&inside).zip(&self.shape);
                    let places = axes().map(|(((place, chunk), inside), length)| (place * chunk + inside, *length));
                    if places.clone().all(|(place, length)| place < length) {
                        texts[places.fold(0, |all, (place, length)| all * length + place)] = text;
                        wanted = wanted.saturating_sub(1);
                    }
                    next(&mut inside, &self.chunks);
                }
                if wanted > 0 {
                    return Err(damaged!("a chunk of text is too short"));
                }
            }
        }
        Ok(texts)
    }

    fn read_chunk_of_text(&self, place: &[usize], opened: &Opened) -> Result<Option<Vec<String>>> {
        let mut tries = 0;
        let read = |rooms: &mut [Room]| {
            if tries > 0 {
                self.forget(place, opened);
            }
            tries += 1;
            let Some(chunk) = self.chunk(place, opened)? else {
                return Ok(None);
            };
            let Room { packed, unpacked } = &mut rooms[0];
            let result = chunk.read_at(packed.sized(chunk.size() as usize)?, 0);
            chunk.check()?;
            result?;
            let packed = self.codecs.checked(packed.bytes())?;
            // Nobody knows before how long it will be. Memory that stays empty costs nothing.
            let unpacked = unpacked.sized(LONGEST_TEXT)?;
            let size = Desk::with(|desk| self.codecs.codec.decode(&mut desk.decoder, packed, unpacked))?;
            texts_of_any_length(&unpacked[..size]).map(Some)
        };
        let mut read = read;
        steady(|| Room::with(1, &mut read))
    }
}

/// The type of whole numbers that stand for times, and what times these are.
fn times(about: Option<&Value>) -> (Option<Value>, Option<String>) {
    about.and_then(kind::time).unzip()
}

/// Go on to the next place of a grid, along the last axis first.
fn next(place: &mut [usize], counts: &[usize]) {
    for (place, count) in place.iter_mut().zip(counts).rev() {
        *place += 1;
        if *place < *count {
            return;
        }
        *place = 0;
    }
}

/// Text of any length: how many there are, and then each with its length.
fn texts_of_any_length(bytes: &[u8]) -> Result<Vec<String>> {
    let cut = || damaged!("a chunk of text is cut off");
    let number = |bytes: &mut &[u8]| {
        let (number, rest) = bytes.split_first_chunk().ok_or_else(cut)?;
        *bytes = rest;
        Ok::<_, Error>(u32::from_le_bytes(*number) as usize)
    };
    let mut rest = bytes;
    let mut texts = Vec::new();
    for _ in 0..number(&mut rest)? {
        let length = number(&mut rest)?;
        let (text, after) = rest.split_at_checked(length).ok_or_else(cut)?;
        texts.push(String::from_utf8_lossy(text).into_owned());
        rest = after;
    }
    Ok(texts)
}

pub fn list(value: Option<&Value>) -> &[Value] {
    value.and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
}

pub fn lengths(value: Option<&Value>) -> Result<Vec<usize>> {
    let number = |value: &Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
    let lengths = value.and_then(Value::as_array).and_then(|list| list.iter().map(number).collect());
    lengths.ok_or_else(|| damaged!("a shape is {value:?}"))
}

fn texts(values: &[Value]) -> Vec<String> {
    values.iter().map(|value| value.as_str().unwrap_or_default().to_owned()).collect()
}
