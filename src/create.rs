//! Descriptions of new arrays.

use bolide_base::{DType, Result};
use serde_json::{Value, json};

use crate::error::argument;
use crate::filter::Filter;
use crate::kind::text_of;
use crate::uneven::{self, Edges};
use crate::{Form, Kind, Map};

/// The files that describe something, and what is in them.
pub type Files = Vec<(&'static str, Value)>;

/// What a new array should be.
#[derive(Clone, Debug)]
pub struct New {
    pub form: Form,
    pub shape: Vec<usize>,
    /// The shape of the parts that are compressed on their own, or something that makes sense for most.
    pub chunks: Option<Vec<usize>>,
    /// The shape of what one file has, if that is several chunks. Only version 3 has this.
    pub shards: Option<Vec<usize>>,
    /// The lengths of the files along each axis, if they are not all the same. A file has a single chunk, or several if
    /// there is a shape for `chunks`. Only version 3 has this, and not everybody reads it.
    pub edges: Option<Vec<Edges>>,
    /// What happens to every chunk before it is written, or what Zarr itself does if nobody says anything. Each is a name,
    /// or an object as in the descriptions of either version.
    pub codecs: Option<Vec<Value>>,
    /// The value of chunks that nobody wrote, as in a description. Null is 0, false or nothing.
    pub fill: Value,
    /// Whether the values of a chunk lie along the first axis first, as in Fortran.
    pub is_reversed: bool,
    /// The sign between the numbers of a chunk in the name of its file.
    pub separator: Option<char>,
    /// The names of the axes. Empty ones are no names.
    pub dimensions: Option<Vec<String>>,
    pub attributes: Map,
}

/// A chunk whose shape nobody has said has about so many bytes at most.
const USUAL: usize = 1 << 22;

impl New {
    /// An array of this shape with values of this type, and what is usual for the rest.
    pub fn of(form: impl Into<Form>, shape: &[usize]) -> New {
        New {
            form: form.into(),
            shape: shape.to_vec(),
            chunks: None,
            shards: None,
            edges: None,
            codecs: None,
            fill: Value::Null,
            is_reversed: false,
            separator: None,
            dimensions: None,
            attributes: Map::new(),
        }
    }

    /// The files that describe it. The last one of them makes it an array.
    pub fn describe(&self, version: u8) -> Result<Files> {
        let axes = self.shape.len();
        for (what, shape) in [("chunks", &self.chunks), ("shards", &self.shards)] {
            if let Some(shape) = shape.as_ref().filter(|shape| shape.len() != axes || shape.contains(&0)) {
                return Err(argument!("{what} of {shape:?} do not fit an array of {:?}", self.shape));
            }
        }
        if self.dimensions.as_ref().is_some_and(|names| names.len() != axes) {
            return Err(argument!("{:?} are not the names of {axes} axes", self.dimensions));
        }
        let is_known = matches!((version, self.separator), (2 | 3, None | Some('.' | '/')));
        if !is_known {
            return Err(argument!("there is no version {version} of Zarr with the separator {:?}", self.separator));
        }
        if self.edges.is_some() && (version == 2 || self.shards.is_some()) {
            return Err(argument!(
                "only version 3 of Zarr has chunks or shards of different sizes, and one or the other"
            ));
        }
        let chunks = self.chunks.clone().unwrap_or_else(|| self.usual_chunks());
        let fill = self.form.fill(&self.fill)?;
        match version {
            2 => self.version_2(&chunks, &fill),
            _ => self.version_3(chunks, &fill),
        }
    }

    /// Halves of the longest axis, again and again, until a chunk has no more bytes than usual.
    fn usual_chunks(&self) -> Vec<usize> {
        // Nobody knows how long text is, but 16 bytes are a good guess.
        let size = self.form.size().unwrap_or(16).max(1);
        let mut chunks = self.shards.clone().unwrap_or_else(|| self.shape.clone());
        chunks.iter_mut().for_each(|length| *length = (*length).max(1));
        while chunks.iter().fold(size, |all, &length| all.saturating_mul(length)) > USUAL {
            // The first one, if several are as long.
            let longest = chunks.iter_mut().rev().max_by_key(|length| **length);
            match longest {
                // Halves of a shard have to fill it.
                Some(length) if *length > 1 && (self.shards.is_none() || length.is_multiple_of(2)) => {
                    *length = length.div_ceil(2);
                }
                _ => break,
            }
        }
        chunks
    }

    fn version_2(&self, chunks: &[usize], fill: &[u8]) -> Result<Files> {
        if self.shards.is_some() {
            return Err(argument!("version 2 of Zarr has no shards"));
        }
        let mut attributes = self.attributes.clone();
        if let Some(names) = &self.dimensions {
            attributes.insert("_ARRAY_DIMENSIONS".into(), json!(names));
        }
        let codecs = self.codecs.clone().unwrap_or_else(|| vec!["zstd".into()]);
        let codecs = codecs.iter().map(|codec| Named::of(codec)?.version_2(&self.form)).collect::<Result<Vec<_>>>()?;
        // The last one is the compressor, if it is none of those that change numbers.
        let is_packed = codecs.last().is_some_and(|codec| {
            let name = codec["id"].as_str().unwrap_or_default();
            !Filter::is_known(name) && !matches!(name, "shuffle" | "crc32" | "crc32c" | "adler32" | "fletcher32")
        });
        let (filters, compressor) = codecs.split_at(codecs.len() - usize::from(is_packed));
        let way = match self.form.kind {
            Kind::Text => Some(json!({"id": "vlen-utf8"})),
            Kind::Blobs => Some(json!({"id": "vlen-bytes"})),
            _ => None,
        };
        let filters: Vec<_> = way.iter().chain(filters).cloned().collect();
        let about = json!({
            "zarr_format": 2,
            "shape": self.shape,
            "chunks": chunks,
            "dtype": self.form.name_2()?,
            "compressor": compressor.first(),
            // For xarray, this is also the value of everything that is missing. So it has to be there only on purpose.
            "fill_value": if self.fill.is_null() { Value::Null } else { self.form.describe_fill(fill, 2) },
            "order": if self.is_reversed { "F" } else { "C" },
            "filters": if filters.is_empty() { Value::Null } else { filters.into() },
            "dimension_separator": self.separator.unwrap_or('.').to_string(),
        });
        let mut files = vec![(".zarray", about)];
        if !attributes.is_empty() {
            files.insert(0, (".zattrs", attributes.into()));
        }
        Ok(files)
    }

    fn version_3(&self, chunks: Vec<usize>, fill: &[u8]) -> Result<Files> {
        let mut codecs = self.codecs_3()?;
        let mut grid = json!({"name": "regular", "configuration": {"chunk_shape": chunks}});
        if let Some(shards) = &self.shards {
            if shards.iter().zip(&chunks).any(|(shard, chunk)| !shard.is_multiple_of(*chunk)) {
                return Err(argument!("chunks of {chunks:?} do not fill shards of {shards:?}"));
            }
            grid = json!({"name": "regular", "configuration": {"chunk_shape": shards}});
        }
        if let Some(edges) = &self.edges {
            let uneven = uneven::check(edges, &self.shape)?;
            if self.chunks.is_some() && !uneven.is_filled_by(&chunks) {
                return Err(argument!("chunks of {chunks:?} do not fill every shard"));
            }
            grid = uneven.describe();
        }
        if self.shards.is_some() || self.edges.is_some() && self.chunks.is_some() {
            let about = json!({
                "chunk_shape": chunks,
                "codecs": codecs,
                "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "crc32c"}],
                "index_location": "end",
            });
            codecs = vec![json!({"name": "sharding_indexed", "configuration": about})];
        }
        let mut about = json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": self.shape,
            "data_type": self.form.name_3()?,
            "chunk_grid": grid,
            "chunk_key_encoding": {
                "name": "default",
                "configuration": {"separator": self.separator.unwrap_or('/').to_string()},
            },
            "fill_value": self.form.describe_fill(fill, 3),
            "codecs": codecs,
            "attributes": self.attributes,
        });
        if let Some(names) = &self.dimensions {
            let name = |name: &String| if name.is_empty() { Value::Null } else { name.as_str().into() };
            about["dimension_names"] = names.iter().map(name).collect();
        }
        Ok(vec![("zarr.json", about)])
    }

    /// What happens to a chunk, with the step in the middle that makes bytes of numbers, which hardly anybody writes.
    fn codecs_3(&self) -> Result<Vec<Value>> {
        let codecs = self.codecs.clone().unwrap_or_else(|| vec!["zstd".into()]);
        let mut codecs = codecs.iter().map(Named::of).collect::<Result<Vec<_>>>()?;
        if self.is_reversed && self.shape.len() > 1 {
            let order: Vec<_> = (0..self.shape.len()).rev().collect();
            let about = json!({"order": order});
            codecs.insert(0, Named { name: "transpose".into(), is_theirs: false, about: about_of(about) });
        }
        let is_first = |codec: &Named| {
            Filter::is_known(&codec.name) || codec.is_one_of(&["transpose", "scale_offset", "cast_value"])
        };
        let at = codecs.iter().position(|codec| !is_first(codec)).unwrap_or(codecs.len());
        let makes_bytes = |codec: &Named| {
            codec.is_one_of(&["bytes", "vlen-utf8", "vlen-bytes", "sharding_indexed", "pcodec", "zfpy"])
        };
        if !codecs.get(at).is_some_and(makes_bytes) {
            let name = match self.form.kind {
                Kind::Text => "vlen-utf8",
                Kind::Blobs => "vlen-bytes",
                _ => "bytes",
            };
            codecs.insert(at, Named { name: name.into(), is_theirs: false, about: Map::new() });
        }
        codecs.into_iter().map(|codec| codec.version_3(&self.form)).collect()
    }
}

/// A codec with its settings.
struct Named {
    name: String,
    /// Whether it is that of the library numcodecs, and not that of Zarr with the same name.
    is_theirs: bool,
    about: Map,
}

fn about_of(value: Value) -> Map {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

impl Named {
    fn of(codec: &Value) -> Result<Named> {
        let wrong = || argument!("{codec} is no codec. It is a name, or an object with the name");
        let (name, about) = match codec {
            Value::String(name) => (name.as_str(), Map::new()),
            Value::Object(about) if about.contains_key("id") => {
                let mut about = about.clone();
                let name = codec["id"].as_str().ok_or_else(wrong)?;
                about.remove("id");
                (name, about)
            }
            Value::Object(about) => {
                let settings = about.get("configuration").cloned().unwrap_or_default();
                (about.get("name").and_then(Value::as_str).ok_or_else(wrong)?, about_of(settings))
            }
            _ => return Err(wrong()),
        };
        let theirs = name.strip_prefix("numcodecs.");
        Ok(Named { name: theirs.unwrap_or(name).to_owned(), is_theirs: theirs.is_some(), about })
    }

    fn is_one_of(&self, names: &[&str]) -> bool {
        names.contains(&&*self.name)
    }

    /// Give it a setting if it has none.
    fn or(&mut self, key: &str, value: impl Into<Value>) {
        if self.about.get(key).is_none_or(Value::is_null) {
            self.about.insert(key.into(), value.into());
        }
    }

    /// What both versions need to know.
    fn complete(&mut self, form: &Form) -> Result<()> {
        let size = form.size().unwrap_or(1);
        match &*self.name {
            "delta" | "fixedscaleoffset" | "quantize" => self.or("dtype", form.name_2()?),
            "astype" => self.or("decode_dtype", form.name_2()?),
            "shuffle" => self.or("elementsize", size),
            "blosc" => {
                self.or("cname", "lz4");
                self.or("clevel", 5);
                self.or("blocksize", 0);
                self.or("shuffle", if size == 1 { "bitshuffle" } else { "shuffle" });
            }
            "zstd" => self.or("level", 0),
            "gzip" => self.or("level", 5),
            _ => {}
        }
        Ok(())
    }

    fn version_2(mut self, form: &Form) -> Result<Value> {
        if self.is_one_of(&["transpose", "scale_offset", "cast_value", "bytes", "sharding_indexed"]) {
            return Err(argument!("version 2 of Zarr has no {}", self.name));
        }
        self.complete(form)?;
        if self.name == "blosc" {
            let names = ["noshuffle", "shuffle", "bitshuffle"];
            let number = names.iter().position(|name| self.about["shuffle"] == **name);
            if let Some(number) = number {
                self.about.insert("shuffle".into(), number.into());
            }
        }
        let mut about = Map::new();
        about.insert("id".into(), self.name.into());
        about.extend(self.about);
        Ok(about.into())
    }

    fn version_3(mut self, form: &Form) -> Result<Value> {
        self.complete(form)?;
        // Zarr has these itself, and all readers know them.
        let is_same = !self.is_theirs || self.is_one_of(&["blosc", "zstd", "gzip"]);
        let is_of_zarr = self.is_one_of(&[
            "blosc",
            "bytes",
            "cast_value",
            "crc32c",
            "gzip",
            "scale_offset",
            "sharding_indexed",
            "transpose",
            "vlen-bytes",
            "vlen-utf8",
            "zstd",
        ]);
        match &*self.name {
            "blosc" => {
                let names = ["noshuffle", "shuffle", "bitshuffle"];
                let name = match self.about["shuffle"].as_i64() {
                    Some(-1) => Some(&names[if form.size() == Some(1) { 2 } else { 1 }]),
                    number => number.and_then(|number| names.get(usize::try_from(number).ok()?)),
                };
                if let Some(name) = name {
                    self.about.insert("shuffle".into(), (*name).into());
                }
                self.or("typesize", form.size().unwrap_or(1));
            }
            "zstd" => self.or("checksum", false),
            "bytes" if form.has_units() => self.or("endian", if form.is_swapped { "big" } else { "little" }),
            _ => {}
        }
        Ok(match is_same && is_of_zarr {
            true if self.about.is_empty() => json!({"name": self.name}),
            true => json!({"name": self.name, "configuration": self.about}),
            // zarr-python wants settings here, even if there are none.
            false => json!({"name": format!("numcodecs.{}", self.name), "configuration": self.about}),
        })
    }
}

impl Form {
    /// Whether anything in it has an order of bytes.
    fn has_units(&self) -> bool {
        self.kind.unit() > 1 || self.fields.iter().any(|field| field.form.has_units())
    }

    /// The type in a description of version 2.
    pub fn name_2(&self) -> Result<Value> {
        if let Kind::Record(_) = self.kind {
            let fields = self.fields.iter().map(|field| {
                let name = field.form.name_2()?;
                Ok(match field.form.inner.is_empty() || name.as_str().is_some_and(|name| name.starts_with("|V")) {
                    true => json!([field.name, name]),
                    false => json!([field.name, name, field.form.inner]),
                })
            });
            return fields.collect();
        }
        if self.bits.is_some() {
            return Err(argument!("this version does not write integers with less than a byte"));
        }
        let order = match self.is_swapped != cfg!(target_endian = "big") {
            _ if self.kind.unit() == 1 => '|',
            true => '>',
            false => '<',
        };
        if let Some(time) = &self.time {
            // Such as `datetime64[ns]`.
            let (name, unit) = time.split_once('[').unwrap_or((time, "generic]"));
            return Ok(format!("{order}{}8[{unit}", if name == "datetime64" { 'M' } else { 'm' }).into());
        }
        let name = match self.kind {
            Kind::Number(DType::UInt8) if !self.inner.is_empty() => return Ok(format!("|V{}", self.count()).into()),
            Kind::Number(DType::BFloat16) => return Ok("bfloat16".into()),
            Kind::Number(dtype) => {
                let letter = match dtype {
                    DType::Bool => 'b',
                    DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => 'i',
                    DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => 'u',
                    DType::Complex64 | DType::Complex128 => 'c',
                    _ => 'f',
                };
                format!("{letter}{}", dtype.size())
            }
            Kind::Letters(count) => format!("U{count}"),
            Kind::Bytes(count) => format!("S{count}"),
            _ => "O".into(),
        };
        Ok(format!("{order}{name}").into())
    }

    /// The type in a description of version 3.
    pub fn name_3(&self) -> Result<Value> {
        if self.bits.is_some() {
            return Err(argument!("this version does not write integers with less than a byte"));
        }
        if let Some(time) = &self.time {
            let (name, unit) = time.split_once('[').unwrap_or((time, "generic]"));
            let unit = unit.trim_end_matches(']');
            let digits = unit.len() - unit.trim_start_matches(|letter: char| letter.is_ascii_digit()).len();
            let about = json!({"unit": unit[digits..], "scale_factor": unit[..digits].parse().unwrap_or(1)});
            return Ok(json!({"name": format!("numpy.{name}"), "configuration": about}));
        }
        let with_length = |name: &str, bytes: usize| json!({"name": name, "configuration": {"length_bytes": bytes}});
        Ok(match self.kind {
            Kind::Number(DType::UInt8) if self.inner.len() == 1 => with_length("raw_bytes", self.count()),
            _ if !self.inner.is_empty() => {
                return Err(argument!("version 3 of Zarr has no arrays in records"));
            }
            Kind::Number(dtype) => dtype.name().into(),
            Kind::Letters(count) => with_length("fixed_length_utf32", 4 * count),
            Kind::Bytes(count) => with_length("null_terminated_bytes", count),
            Kind::Text => "string".into(),
            Kind::Blobs => "variable_length_bytes".into(),
            Kind::Record(_) => {
                let fields =
                    self.fields.iter().map(|field| Ok(json!({"name": field.name, "data_type": field.form.name_3()?})));
                json!({"name": "struct", "configuration": {"fields": fields.collect::<Result<Vec<_>>>()?}})
            }
        })
    }

    /// What a description says about a value with these bytes, which come in the order of this computer.
    pub fn describe_fill(&self, bytes: &[u8], version: u8) -> Value {
        if let Kind::Record(_) = self.kind {
            if version == 2 {
                let mut bytes = bytes.to_vec();
                self.swap(&mut bytes);
                return text_of(&bytes).into();
            }
            let field = |field: &crate::Field| (field.name.clone(), field.form.describe_fill(&bytes[field.bytes()], 3));
            return Value::Object(self.fields.iter().map(field).collect());
        }
        if !self.inner.is_empty() {
            return text_of(bytes).into();
        }
        self.kind.describe(bytes, version)
    }
}
