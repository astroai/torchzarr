//! Descriptions of arrays: shapes, chunks, types and names of the axes.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::iter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::steady::steady;
use bolide_base::{DType, Error, Result, pool};
use bolide_codecs::Buffer;
use serde_json::Value;

use crate::Map;
use crate::chunk::{Chunk, Opened, Sharding, Shards, places};
use crate::codec::{Desk, Room};
use crate::codecs::Codecs;
use crate::error::{argument, damaged, unsupported};
use crate::far::Files;
use crate::form::Form;
use crate::kept::Kept;
use crate::kind::Kind;
use crate::read::Span;
use crate::uneven::Uneven;

/// Neither more bytes nor more pieces of text than these are the names of something.
pub const LONGEST_TEXT: usize = 1 << 26;
const MOST_TEXTS: usize = 1 << 23;
/// All that version 3 of Zarr has in the description of an array.
const KEYS: [&str; 11] = [
    "zarr_format",
    "node_type",
    "shape",
    "data_type",
    "chunk_grid",
    "chunk_key_encoding",
    "fill_value",
    "codecs",
    "attributes",
    "dimension_names",
    "storage_transformers",
];

#[derive(Clone, Debug)]
pub struct Array {
    path: PathBuf,
    pub shape: Vec<usize>,
    /// What each value is.
    pub form: Form,
    /// The names of the axes, if the file has them.
    pub dimensions: Vec<String>,
    /// Shared, because some are longer than what a small read takes, and arrays are copied often.
    pub attributes: Arc<Map>,
    /// The shape of every chunk. Those at the ends of the axes reach over them. If they are not all the same, this is the
    /// longest one along each axis.
    pub(crate) chunks: Vec<usize>,
    /// If files are not all as long as the others: chunks, or shards.
    pub(crate) uneven: Option<Arc<Uneven>>,
    /// The numbers of the first file, if this is a part of an array with such files.
    first: Vec<usize>,
    pub(crate) is_version_2: bool,
    /// If files have many chunks each.
    pub(crate) shards: Option<Arc<Shards>>,
    /// What stands in front of the numbers of a chunk in the name of its file, and between them.
    prefix: &'static str,
    separator: char,
    pub(crate) codecs: Codecs,
    /// The bytes of a value in a chunk, and the first of them that is wanted. If this is a field of an array of records,
    /// a chunk still has whole records.
    pub(crate) stored: usize,
    pub(crate) start: usize,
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
        let mut form = Form::version_2(about.get("dtype").unwrap_or(&Value::Null))?;
        // The way in which text of any length is written counts as a filter.
        let mut filters = list(about.get("filters"));
        if form.kind == Kind::Text {
            let Some((first, rest)) = filters.split_first() else {
                return Err(unsupported!("the array holds objects of Python"));
            };
            form.kind = match first.get("id").and_then(Value::as_str) {
                Some("vlen-utf8") => Kind::Text,
                Some("vlen-bytes") => Kind::Blobs,
                _ => return Err(unsupported!("the array holds objects of Python")),
            };
            filters = rest;
        }
        let shape = lengths(about.get("shape"))?;
        let is_reversed = about.get("order").and_then(Value::as_str) == Some("F");
        let codecs = Codecs::version_2(filters, about.get("compressor"), shape.len(), is_reversed, &form)?;
        let dimensions = attributes.get("_ARRAY_DIMENSIONS").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape,
            dimensions: dimensions.map(|names| texts(names)).unwrap_or_default(),
            attributes: attributes.into(),
            chunks: lengths(about.get("chunks"))?,
            uneven: None,
            first: Vec::new(),
            is_version_2: true,
            shards: None,
            prefix: "",
            separator: match about.get("dimension_separator").and_then(Value::as_str) {
                Some("/") => '/',
                _ => '.',
            },
            codecs,
            has_fill: about.get("fill_value").is_some_and(|value| !value.is_null()),
            fill: form.fill(about.get("fill_value").unwrap_or(&Value::Null))?,
            stored: form.size().unwrap_or(1),
            start: 0,
            form,
            kept: Arc::default(),
            far: None,
        }
        .checked()
    }

    pub(crate) fn version_3(path: &Path, about: &Value) -> Result<Array> {
        // Anything else can change what the numbers are, unless it says that nobody has to understand it.
        let is_strange = |(key, value): &(&String, &Value)| {
            !KEYS.contains(&key.as_str()) && value.get("must_understand") != Some(&Value::Bool(false))
        };
        if let Some((key, _)) = about.as_object().into_iter().flatten().find(is_strange) {
            return Err(unsupported!("the description has {key:?}, which this version does not know"));
        }
        let has_transformers = |list: &Vec<Value>| !list.is_empty();
        if about.get("storage_transformers").and_then(Value::as_array).is_some_and(has_transformers) {
            return Err(unsupported!("chunks are stored in a way of their own"));
        }
        let form = Form::version_3(about.get("data_type").unwrap_or(&Value::Null))?;
        let shape = lengths(about.get("shape"))?;
        let grid = about.get("chunk_grid").unwrap_or(&Value::Null);
        let (mut chunks, uneven) = match grid.get("name").and_then(Value::as_str) {
            Some("regular") => (lengths(grid.pointer("/configuration/chunk_shape"))?, None),
            Some("rectilinear") => {
                let uneven = Uneven::parse(grid, &shape)?;
                (uneven.longest(), Some(Arc::new(uneven)))
            }
            name => return Err(unsupported!("the chunks lie in the grid {name:?}")),
        };
        let fill = form.fill(about.get("fill_value").unwrap_or(&Value::Null))?;
        // Text of any length has no bytes that a chunk could be filled with.
        let filler = if form.kind.is_any_length() { &[] } else { &*fill };
        let mut shards = None;
        let codecs = match list(about.get("codecs")) {
            [shard] if shard.get("name").and_then(Value::as_str) == Some("sharding_indexed") => {
                let about = shard.get("configuration").unwrap_or(&Value::Null);
                let sharding = Sharding::parse(about, shape.len(), &form, filler)?;
                let (inner, codecs) = (sharding.chunk.clone(), sharding.codecs.clone());
                if uneven.as_ref().is_some_and(|uneven| !uneven.is_filled_by(&inner)) {
                    return Err(damaged!("chunks of {inner:?} do not fill every shard"));
                }
                shards = Some(Arc::new(Shards::new(sharding, &shape, &chunks)?));
                chunks = inner;
                codecs
            }
            list => Codecs::version_3(list, shape.len(), &form, filler)?,
        };
        let keys = about.get("chunk_key_encoding");
        let separator = keys.and_then(|keys| keys.pointer("/configuration/separator")?.as_str());
        let (prefix, separator) = match (keys.and_then(|keys| keys.get("name")?.as_str()), separator) {
            (Some("default"), Some("/") | None) => ("c/", '/'),
            (Some("default"), Some(".")) => ("c.", '.'),
            (Some("v2"), Some("/")) => ("", '/'),
            (Some("v2"), Some(".") | None) => ("", '.'),
            _ => return Err(unsupported!("the files of chunks have other names")),
        };
        let names = about.get("dimension_names").and_then(Value::as_array);
        Array {
            path: path.to_owned(),
            shape,
            dimensions: names.map(|names| texts(names)).unwrap_or_default(),
            attributes: about.get("attributes").and_then(Value::as_object).cloned().unwrap_or_default().into(),
            chunks,
            uneven,
            first: Vec::new(),
            is_version_2: false,
            shards,
            prefix,
            separator,
            has_fill: about.get("fill_value").is_some_and(|value| !value.is_null()),
            fill,
            stored: form.size().unwrap_or(1),
            start: 0,
            form: form.with_order(codecs.is_swapped),
            codecs,
            kept: Arc::default(),
            far: None,
        }
        .checked()
    }

    /// Refuse what no file can have, and give the empty value the order of bytes that all others have.
    fn checked(mut self) -> Result<Array> {
        let volume = |shape: &[usize]| {
            let size = self.form.size().unwrap_or(1);
            let volume = shape.iter().try_fold(size, |all, &n| all.checked_mul(n));
            volume.filter(|&volume| volume <= isize::MAX as usize)
        };
        if self.chunks.len() != self.shape.len() || self.chunks.contains(&0) {
            return Err(damaged!("chunks of {:?} do not fill {:?}", self.chunks, self.shape));
        }
        if volume(&self.shape).is_none() || volume(&self.chunks).is_none() {
            return Err(damaged!("no array has {:?} values in chunks of {:?}", self.shape, self.chunks));
        }
        self.form.swap(&mut self.fill);
        Ok(self)
    }

    /// One field of an array of records, which shares its chunks with all others.
    pub fn field(&self, name: &str) -> Result<Array> {
        if !self.form.inner.is_empty() {
            return Err(unsupported!(
                "{}: every value has several records, which come as a whole",
                self.path.display()
            ));
        }
        let field = self.form.fields.iter().find(|field| field.name == name);
        let field = field.ok_or_else(|| {
            let names: Vec<_> = self.form.fields.iter().map(|field| &*field.name).collect();
            argument!("{}: there is no field {name:?}, but {names:?}", self.path.display())
        })?;
        Ok(Array {
            form: field.form.clone(),
            fill: self.fill[field.bytes()].to_vec(),
            start: self.start + field.start,
            uneven: self.uneven_again(),
            ..self.clone()
        })
    }

    /// The same for a description with another shape.
    pub(crate) fn with_shape(&self, shape: &[usize]) -> Result<Array> {
        let uneven = self.uneven.as_ref().map(|uneven| uneven.with_shape(shape)).transpose()?;
        let files = uneven.as_ref().map_or_else(|| self.files().to_vec(), Uneven::longest);
        let array = self.with_files(shape.to_vec(), &files)?;
        Ok(Array {
            uneven: uneven.map(Arc::new),
            first: self.first.clone(),
            attributes: self.attributes.clone(),
            dimensions: self.dimensions.clone(),
            ..array
        })
    }

    /// The part of this shape with all chunks that are in files with the shape `files`, the first of which has these
    /// numbers.
    pub(crate) fn part(&self, shape: Vec<usize>, files: &[usize], first: Vec<usize>) -> Result<Array> {
        Ok(Array { first, ..self.with_files(shape, files)? })
    }

    /// An array with files of another shape, and no more than what is needed to read and to write them.
    fn with_files(&self, shape: Vec<usize>, files: &[usize]) -> Result<Array> {
        let shards = self.shards.as_ref().map(|shards| Shards::new(shards.sharding.clone(), &shape, files));
        let array = Array {
            path: self.path.clone(),
            shape,
            form: self.form.clone(),
            dimensions: Vec::new(),
            attributes: Arc::default(),
            chunks: if self.shards.is_some() { self.chunks.clone() } else { files.to_vec() },
            uneven: None,
            first: Vec::new(),
            is_version_2: self.is_version_2,
            shards: shards.transpose()?.map(Arc::new),
            prefix: self.prefix,
            separator: self.separator,
            codecs: self.codecs.clone(),
            stored: self.stored,
            start: self.start,
            fill: self.fill.clone(),
            has_fill: self.has_fill,
            kept: Arc::default(),
            far: self.far.clone(),
        };
        // The value for chunks that nobody wrote is in the order of the file already.
        Ok(Array { fill: self.fill.clone(), ..array.checked()? })
    }

    /// The same chunks for something else that does not know them yet.
    fn uneven_again(&self) -> Option<Arc<Uneven>> {
        self.uneven.as_ref().map(|uneven| Arc::new(uneven.again()))
    }

    pub(crate) fn in_store(self, far: Option<&Arc<Files>>) -> Array {
        Array { far: far.cloned(), uneven: self.uneven_again(), ..self }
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

    /// The shape of a chunk, which is the smallest part that can be unpacked, apart from the blocks of Blosc. If they are
    /// not all the same, this has the length of the longest one along each axis.
    pub fn chunks(&self) -> &[usize] {
        &self.chunks
    }

    /// How many values a chunk has.
    pub(crate) fn chunk_len(&self) -> usize {
        self.chunks.iter().product()
    }

    /// The shape of the part that is one file, if that has several chunks. If they are not all the same, this has the
    /// length of the longest one along each axis.
    pub fn shards(&self) -> Option<Vec<usize>> {
        let shards = self.shards.as_ref()?;
        Some(shards.counts().iter().zip(&self.chunks).map(|(count, chunk)| count * chunk).collect())
    }

    /// The shape of a file.
    pub(crate) fn files(&self) -> Cow<'_, [usize]> {
        self.shards().map_or(Cow::Borrowed(&*self.chunks), Cow::Owned)
    }

    /// Whether files have different sizes, and not only those at the ends of the axes.
    pub fn is_uneven(&self) -> bool {
        self.uneven.is_some()
    }

    /// How long all files are along each axis, as far as they are inside of the array, if they are not all the same. If
    /// there are more than `most` along an axis, this is an error.
    pub fn lengths(&self, most: usize) -> Result<Option<Vec<Vec<usize>>>> {
        let lengths = self.uneven.as_ref().map(|uneven| {
            let lengths = uneven.lengths(most);
            lengths.ok_or_else(|| unsupported!("{}: there are more than {most} chunks", self.path.display()))
        });
        lengths.transpose()
    }

    /// The bytes of the number that chunks have which nobody wrote, if the file names one. Often it also stands for a
    /// number that is missing.
    pub fn fill(&self) -> Option<Vec<u8>> {
        self.has_fill.then(|| self.native_fill())
    }

    /// The same, or zeros.
    pub(crate) fn native_fill(&self) -> Vec<u8> {
        let mut fill = self.fill.clone();
        self.form.swap(&mut fill);
        fill
    }

    /// The type of the numbers. Text has none.
    pub fn dtype(&self) -> Result<DType> {
        self.form.dtype().map_err(|error| error.at(self.path.display()))
    }

    /// Bytes of a value, for arrays of anything but text of any length.
    pub(crate) fn size(&self) -> Result<usize> {
        let size = self.form.size();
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
    pub(crate) fn grid(&self) -> impl Iterator<Item = usize> {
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
        places(self.grid().collect())
    }

    pub(crate) fn path_named(&self, numbers: &[usize]) -> PathBuf {
        let mut name = self.prefix.to_owned();
        for (i, number) in numbers.iter().enumerate() {
            if i > 0 {
                name.push(self.separator);
            }
            name.push_str(&(number + self.first.get(i).unwrap_or(&0)).to_string());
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
        match self.form.kind.is_any_length() {
            false => self.codecs.most_bytes(self.stored * self.chunk_len()),
            true => LONGEST_TEXT,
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
        if self.form.kind == Kind::Text {
            let texts = self.any_length(&(0..self.len() as u64).collect::<Vec<_>>(), 1)?;
            let runs = texts.chunk_by(|a, b| a == b);
            return Ok(runs.map(|same| (String::from_utf8_lossy(&same[0]).into_owned(), same.len())).collect());
        }
        let (Kind::Letters(_) | Kind::Bytes(_), Some(size)) = (self.form.kind, self.form.size()) else {
            return Err(unsupported!("these are {:?}, and not text", self.form.kind));
        };
        if self.len() > LONGEST_TEXT / size {
            return Err(unsupported!("there are {} pieces of text", self.len()));
        }
        let mut bytes = vec![0; self.len() * size];
        self.read(&Span::whole(&self.shape), &mut bytes, 1)?;
        let (mut runs, mut last): (Vec<(String, usize)>, &[u8]) = (Vec::new(), &[]);
        for bytes in bytes.chunks_exact(size) {
            match runs.last_mut() {
                Some(run) if bytes == last => run.1 += 1,
                _ => runs.push((self.form.text(bytes), 1)),
            }
            last = bytes;
        }
        Ok(runs)
    }

    /// Text or bytes of any length at some places, which count all values in their order.
    pub fn any_length(&self, places: &[u64], threads: usize) -> Result<Vec<Vec<u8>>> {
        if places.len() > MOST_TEXTS {
            return Err(unsupported!("there are {} pieces of text", places.len()));
        }
        if let Some(place) = places.iter().find(|&&place| place >= self.len() as u64) {
            return Err(argument!("there is no value {place} of {}", self.len()));
        }
        if let Some(uneven) = &self.uneven {
            return uneven.any_length(self, places, threads);
        }
        // What is wanted of each chunk: where that is there, and where it goes.
        let mut chunks = BTreeMap::<Vec<usize>, Vec<(usize, usize)>>::new();
        for (to, &place) in places.iter().enumerate() {
            let (mut rest, mut chunk) = (place as usize, vec![0; self.shape.len()]);
            let (mut inside, mut step) = (0, 1);
            for axis in (0..self.shape.len()).rev() {
                let i = rest % self.shape[axis];
                rest /= self.shape[axis];
                chunk[axis] = i / self.chunks[axis];
                inside += i % self.chunks[axis] * step;
                step *= self.chunks[axis];
            }
            chunks.entry(chunk).or_default().push((inside, to));
        }
        let opened = self.opened();
        let found = pool::map_each(chunks.into_iter().collect(), threads, |(chunk, wanted)| {
            let values = self.read_chunk_of_text(&chunk, &opened)?;
            let value = |(inside, to): (usize, usize)| match &values {
                None => Ok((to, self.fill.clone())),
                Some(values) => {
                    let value = values.get(inside).ok_or_else(|| damaged!("a chunk of text is too short"))?;
                    Ok::<_, Error>((to, value.clone()))
                }
            };
            wanted.into_iter().map(value).collect::<Result<Vec<_>>>()
        })?;
        let mut values = vec![Vec::new(); places.len()];
        for (to, value) in found.into_iter().flatten() {
            values[to] = value;
        }
        Ok(values)
    }

    fn read_chunk_of_text(&self, place: &[usize], opened: &Opened) -> Result<Option<Vec<Vec<u8>>>> {
        let mut tries = 0;
        let mut read = |rooms: &mut [Room]| {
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
            self.texts_in(packed.bytes(), unpacked).map(Some)
        };
        steady(|| Room::with(1, &mut read))
    }

    /// All text of a chunk whose file has these bytes.
    pub(crate) fn texts_in(&self, packed: &[u8], room: &mut Buffer) -> Result<Vec<Vec<u8>>> {
        let packed = self.codecs.checked(packed)?;
        // Nobody knows before how long it will be. Memory that stays empty costs nothing.
        let unpacked = room.sized(LONGEST_TEXT)?;
        let size = Desk::with(|desk| self.codecs.decode(desk, packed, &self.chunks, unpacked))?;
        values_of_any_length(&unpacked[..size])
    }

    /// What a read that begins now knows of its files, which is nothing yet.
    pub(crate) fn opened(&self) -> Opened {
        Opened::new(self.far.as_deref())
    }
}

/// Text or bytes of any length: how many there are, and then each with its length.
fn values_of_any_length(bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    let cut = || damaged!("a chunk of text is cut off");
    let number = |bytes: &mut &[u8]| {
        let (number, rest) = bytes.split_first_chunk().ok_or_else(cut)?;
        *bytes = rest;
        Ok::<_, Error>(u32::from_le_bytes(*number) as usize)
    };
    let mut rest = bytes;
    let mut values = Vec::new();
    for _ in 0..number(&mut rest)? {
        let length = number(&mut rest)?;
        let (value, after) = rest.split_at_checked(length).ok_or_else(cut)?;
        values.push(value.to_vec());
        rest = after;
    }
    Ok(values)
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
