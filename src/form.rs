//! What a value of an array is: a number, text, or a record with several of these.

use std::sync::Arc;

use bolide_base::{DType, Result, pool};
use serde_json::Value;

use crate::array::lengths;
use crate::error::{argument, damaged, unsupported};
use crate::kind::{self, Kind, bytes_of};
use crate::numbers::swap;

/// Records in records in records, and so on, end here.
const DEEPEST: usize = 16;
/// No record that is right has more bytes than this.
const LONGEST: usize = 1 << 26;
/// It takes longer to start threads than to copy fewer bytes than this.
const FOR_THREADS: usize = 1 << 18;

#[derive(Clone, Debug, PartialEq)]
pub struct Form {
    pub kind: Kind,
    /// If the numbers are times or durations, what these are, such as `datetime64[ns]`.
    pub time: Option<String>,
    /// The shape of a value that is an array of its own. Others have no axes.
    pub inner: Vec<usize>,
    /// Integers that use only so many bits of their byte.
    pub bits: Option<u32>,
    /// Whether the bytes of the numbers have another order in files than here.
    pub is_swapped: bool,
    /// What a record has.
    pub fields: Arc<[Field]>,
}

/// A part of every record.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    /// Its first byte.
    pub start: usize,
    pub form: Form,
}

impl From<Kind> for Form {
    fn from(kind: Kind) -> Form {
        Form { kind, time: None, inner: Vec::new(), bits: None, is_swapped: false, fields: Arc::default() }
    }
}

impl Form {
    /// From a type of version 2, which is a name as in NumPy, or a list with the fields of a record.
    pub fn version_2(about: &Value) -> Result<Form> {
        Form::parse(about, false, 0)
    }

    /// The same of version 3. The codecs say later which order the bytes have.
    pub fn version_3(about: &Value) -> Result<Form> {
        Form::parse(about, true, 0)
    }

    /// `depth` is the number of records around it.
    fn parse(about: &Value, is_new: bool, depth: usize) -> Result<Form> {
        // Times are whole numbers in a file.
        if let Some((whole, time)) = kind::time(about) {
            return Ok(Form { time: Some(time), ..Form::parse(&whole, is_new, depth)? });
        }
        let name = about.as_str().or(about.get("name").and_then(Value::as_str)).unwrap_or_default();
        let fields = match (is_new, name) {
            (true, "struct" | "structured") => about.pointer("/configuration/fields"),
            (true, _) => None,
            (false, _) => Some(about),
        };
        if let Some(Value::Array(fields)) = fields {
            return Form::record(fields, is_new, depth);
        }
        let raw_bytes = match (is_new, name) {
            (true, "raw_bytes") => about.pointer("/configuration/length_bytes").and_then(Value::as_u64),
            (true, _) => name.strip_prefix('r').and_then(|bits| Some(bits.parse::<u64>().ok()?.div_ceil(8))),
            // The raw bytes of NumPy have no order.
            (false, _) => name.strip_prefix("|V").and_then(|size| size.parse().ok()),
        };
        if let Some(size) = raw_bytes {
            let size = usize::try_from(size).ok().filter(|size| (1..=LONGEST).contains(size));
            let size = size.ok_or_else(|| damaged!("no value has the type {about}"))?;
            return Ok(Form { inner: vec![size], ..Form::from(Kind::Number(DType::UInt8)) });
        }
        // Integers with less than a byte still have one each.
        let (whole, bits) = match name {
            "int4" => ("int8", Some(4)),
            "int2" => ("int8", Some(2)),
            "uint4" => ("uint8", Some(4)),
            "uint2" => ("uint8", Some(2)),
            _ => (name, None),
        };
        if is_new || bits.is_some() || name == "bfloat16" {
            let kind = if bits.is_some() { Kind::version_3(&whole.into())? } else { Kind::version_3(about)? };
            return Ok(Form { bits, ..Form::from(kind) });
        }
        let (kind, is_swapped) = Kind::version_2(name).map_err(|_| unsupported!("there is no type {about}"))?;
        Ok(Form { is_swapped, ..Form::from(kind) })
    }

    fn record(fields: &[Value], is_new: bool, depth: usize) -> Result<Form> {
        if depth >= DEEPEST {
            return Err(unsupported!("more than {DEEPEST} records are in each other"));
        }
        let (mut start, mut made) = (0, Vec::<Field>::new());
        for about in fields {
            let wrong = || damaged!("a record has the field {about}");
            // Pairs came before objects in version 3 as well.
            let name = about.get("name").or(about.get(0)).and_then(Value::as_str).ok_or_else(wrong)?;
            let form = Form::parse(about.get("data_type").or(about.get(1)).ok_or_else(wrong)?, is_new, depth + 1)?;
            let shape = about.get(2).map_or(Ok(Vec::new()), |shape| lengths(Some(shape)))?;
            let form = Form { inner: [shape, form.inner].concat(), ..form };
            let size = form.kind.size().ok_or_else(|| unsupported!("a record has text of any length"))?;
            let size = form.inner.iter().try_fold(size, |all, &length| all.checked_mul(length));
            let end = size.filter(|&size| size > 0 && size <= LONGEST - start).ok_or_else(wrong)? + start;
            // NumPy fills gaps with bytes that have no name.
            if !name.is_empty() {
                if made.iter().any(|field| field.name == name) {
                    return Err(damaged!("a record has two fields with the name {name}"));
                }
                made.push(Field { name: name.to_owned(), start, form });
            }
            start = end;
        }
        match made.is_empty() {
            true => Err(damaged!("a record has no fields")),
            false => Ok(Form { fields: made.into(), ..Form::from(Kind::Record(start)) }),
        }
    }

    /// The type of the numbers. Others have none.
    pub fn dtype(&self) -> Result<DType> {
        self.kind.dtype()
    }

    /// The numbers of a value.
    pub fn count(&self) -> usize {
        self.inner.iter().product()
    }

    /// Bytes of a value. Text of any length has no such number.
    pub fn size(&self) -> Option<usize> {
        self.kind.size().map(|size| size * self.count())
    }

    /// The same, if the bytes of all numbers have another order, or if none have.
    pub fn with_order(self, is_swapped: bool) -> Form {
        let fields = self.fields.iter().cloned();
        let fields = fields.map(|field| Field { form: field.form.with_order(is_swapped), ..field });
        Form { fields: fields.collect(), is_swapped, ..self }
    }

    /// Whether bringing the bytes into the order of this computer changes something.
    pub fn has_swapped(&self) -> bool {
        match self.kind {
            Kind::Record(_) => self.fields.iter().any(|field| field.form.has_swapped()),
            _ => self.is_swapped && self.kind.unit() > 1,
        }
    }

    /// Bring values into the order of bytes of this computer, or back into the one of the files.
    pub fn swap(&self, values: &mut [u8]) {
        match self.kind {
            _ if !self.has_swapped() => {}
            Kind::Record(size) => {
                let fields: Vec<_> = self.fields.iter().filter(|field| field.form.has_swapped()).collect();
                for value in values.chunks_mut(size) {
                    for field in &fields {
                        field.form.swap(&mut value[field.bytes()]);
                    }
                }
            }
            _ => swap(values, self.kind.unit()),
        }
    }

    /// Make whatever a file has something that its type can be. Tensors of booleans hold nothing but 0 and 1.
    pub fn tidy(&self, values: &mut [u8]) {
        match (self.kind, self.bits) {
            (Kind::Number(DType::Bool), _) => values.iter_mut().for_each(|value| *value = u8::from(*value != 0)),
            (Kind::Number(DType::Int8), Some(bits)) => {
                values.iter_mut().for_each(|value| *value = (((*value << (8 - bits)) as i8) >> (8 - bits)) as u8);
            }
            (_, Some(bits)) => values.iter_mut().for_each(|value| *value &= (1 << bits) - 1),
            _ => {}
        }
    }

    /// Whether the values in a file have other bytes than in the memory.
    pub fn is_other_in_files(&self) -> bool {
        self.has_swapped() || self.bits.is_some()
    }

    /// Turn values in the memory into those of a file. The bits of a byte that a small integer does not use are 0 there.
    pub fn pack(&self, values: &mut [u8]) {
        self.swap(values);
        if let Some(bits) = self.bits {
            values.iter_mut().for_each(|value| *value &= (1 << bits) - 1);
        }
    }

    /// The opposite.
    pub fn unpack(&self, values: &mut [u8]) {
        self.swap(values);
        if self.bits.is_some() {
            self.tidy(values);
        }
    }

    /// The type of a file can have fewer numbers than that of a tensor. It is an error if it does not have these.
    pub fn check(&self, values: &[u8]) -> Result<()> {
        if self.bits.is_none() {
            return Ok(());
        }
        let is_there = |&value: &u8| {
            let mut tidy = [value];
            self.tidy(&mut tidy);
            tidy == [value]
        };
        let Some(&value) = values.iter().find(|value| !is_there(value)) else { return Ok(()) };
        let value = if self.kind == Kind::Number(DType::Int8) { i32::from(value as i8) } else { value.into() };
        Err(argument!("{value} is no {}", self.small_name().unwrap_or_default()))
    }

    /// The name of an integer with less than a byte.
    pub fn small_name(&self) -> Option<String> {
        let sign = if self.kind == Kind::Number(DType::UInt8) { "u" } else { "" };
        self.bits.map(|bits| format!("{sign}int{bits}"))
    }

    /// The bytes of the value that chunks have which nobody wrote, in the order of this computer.
    pub fn fill(&self, about: &Value) -> Result<Vec<u8>> {
        let size = self.size().unwrap_or(0);
        match (self.kind, about) {
            (_, Value::Null) => Ok(vec![0; size]),
            (Kind::Record(_), Value::Object(values)) => {
                let mut fill = vec![0; size];
                for field in &*self.fields {
                    let value = field.form.fill(values.get(&field.name).unwrap_or(&Value::Null))?;
                    fill[field.bytes()].copy_from_slice(&value);
                }
                Ok(fill)
            }
            // Bytes, in the order of the file.
            (Kind::Record(_), _) => {
                // Zarr used to write 0 for all of them.
                let zeros = || (about.as_f64() == Some(0.0)).then(|| vec![0; size]);
                let fill = bytes_of(about).filter(|bytes| bytes.len() == size).or_else(zeros);
                let mut fill = fill.ok_or_else(|| damaged!("empty records of {size} bytes are {about}"))?;
                self.swap(&mut fill);
                Ok(fill)
            }
            _ if self.inner.is_empty() => {
                let fill = self.kind.fill(about)?;
                self.check(&fill)?;
                Ok(fill)
            }
            // Raw bytes, or a field that has several numbers.
            _ => match bytes_of(about).filter(|bytes| bytes.len() == size) {
                Some(fill) => Ok(fill),
                None => Ok(self.kind.fill(about)?.repeat(self.count())),
            },
        }
    }

    /// What this is in many records of `size` bytes, where it starts at the byte `start` of each.
    pub fn column(&self, records: &[u8], size: usize, start: usize, out: &mut [u8], threads: usize) -> Result<()> {
        let width = self.size().unwrap_or(0).max(1);
        let threads = if out.len() < FOR_THREADS { 1 } else { threads };
        let step = out.len().div_ceil(width).div_ceil(threads).max(1);
        let parts = records.chunks(step * size).zip(out.chunks_mut(step * width));
        pool::run_each(parts.collect(), threads, |(records, out)| {
            match width {
                1 => pick::<1>(records, size, start, out),
                2 => pick::<2>(records, size, start, out),
                4 => pick::<4>(records, size, start, out),
                8 => pick::<8>(records, size, start, out),
                _ => {
                    for (record, out) in records.chunks_exact(size).zip(out.chunks_exact_mut(width)) {
                        out.copy_from_slice(&record[start..][..width]);
                    }
                }
            }
            self.tidy(out);
            Ok(())
        })
    }

    /// Text that has room for so many letters or bytes in each value.
    pub fn texts(&self, bytes: &[u8]) -> Vec<String> {
        let size = self.kind.size().unwrap_or(0).max(1);
        bytes.chunks_exact(size).map(|bytes| self.text(bytes)).collect()
    }

    pub fn text(&self, bytes: &[u8]) -> String {
        match self.kind {
            Kind::Letters(_) => {
                let letters = bytes.as_chunks().0.iter().map(|&letter| u32::from_ne_bytes(letter));
                let letters = letters.take_while(|&letter| letter != 0);
                letters.map(|letter| char::from_u32(letter).unwrap_or(char::REPLACEMENT_CHARACTER)).collect()
            }
            _ => {
                let end = bytes.iter().position(|&byte| byte == 0).unwrap_or(bytes.len());
                String::from_utf8_lossy(&bytes[..end]).into_owned()
            }
        }
    }
}

impl Field {
    /// Where it is in a record.
    pub fn bytes(&self) -> std::ops::Range<usize> {
        self.start..self.start + self.form.size().unwrap_or(0)
    }
}

fn pick<const N: usize>(records: &[u8], size: usize, start: usize, out: &mut [u8]) {
    for (record, out) in records.chunks_exact(size).zip(out.as_chunks_mut::<N>().0) {
        out.copy_from_slice(&record[start..start + N]);
    }
}
