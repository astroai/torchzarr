//! What the values of an array are.

use bolide_base::{DType, Result};
use half::{bf16, f16};
use serde_json::Value;

use crate::error::{argument, damaged, unsupported};
use crate::exact::Wide;
use crate::loose::NUMBER;
use crate::numbers::{Number, Numbers, with_number};

/// The types of numbers that Zarr has.
const NUMBERS: [DType; 15] = [
    DType::Bool,
    DType::Int8,
    DType::Int16,
    DType::Int32,
    DType::Int64,
    DType::UInt8,
    DType::UInt16,
    DType::UInt32,
    DType::UInt64,
    DType::Float16,
    DType::BFloat16,
    DType::Float32,
    DType::Float64,
    DType::Complex64,
    DType::Complex128,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Number(DType),
    /// Text with room for so many letters, each of which has 4 bytes.
    Letters(usize),
    /// Text in so many bytes.
    Bytes(usize),
    /// Text of any length.
    Text,
    /// Bytes of any length.
    Blobs,
    /// Several values of other kinds, which have so many bytes together.
    Record(usize),
}

impl Kind {
    /// From a name of version 2 as in NumPy, such as `<f4`. It also says whether the bytes are swapped.
    pub fn version_2(name: &str) -> Result<(Kind, bool)> {
        let unknown = || unsupported!("there is no type {name:?}");
        let (order, rest) = name.split_at_checked(1).ok_or_else(unknown)?;
        let (letter, size) = rest.split_at_checked(1).ok_or_else(unknown)?;
        if (order, letter) == ("|", "O") {
            return Ok((Kind::Text, false));
        }
        let size: usize = size.parse().map_err(|_| unknown())?;
        let kind = match (letter, size) {
            ("b", 1) => Kind::Number(DType::Bool),
            ("i", 1) => Kind::Number(DType::Int8),
            ("i", 2) => Kind::Number(DType::Int16),
            ("i", 4) => Kind::Number(DType::Int32),
            ("i", 8) => Kind::Number(DType::Int64),
            ("u", 1) => Kind::Number(DType::UInt8),
            ("u", 2) => Kind::Number(DType::UInt16),
            ("u", 4) => Kind::Number(DType::UInt32),
            ("u", 8) => Kind::Number(DType::UInt64),
            ("f", 2) => Kind::Number(DType::Float16),
            ("f", 4) => Kind::Number(DType::Float32),
            ("f", 8) => Kind::Number(DType::Float64),
            ("c", 8) => Kind::Number(DType::Complex64),
            ("c", 16) => Kind::Number(DType::Complex128),
            ("U", 1..=0xffff) => Kind::Letters(size),
            ("S", 1..=0xffff) => Kind::Bytes(size),
            _ => return Err(unknown()),
        };
        let is_big = match order {
            "<" => false,
            ">" => true,
            "|" => cfg!(target_endian = "big"),
            _ => return Err(unknown()),
        };
        Ok((kind, is_big != cfg!(target_endian = "big")))
    }

    pub fn version_3(about: &Value) -> Result<Kind> {
        let name = about.as_str().or(about.get("name").and_then(Value::as_str));
        let number = name.and_then(DType::named).filter(|dtype| NUMBERS.contains(dtype));
        let length = || {
            let length = about.pointer("/configuration/length_bytes").and_then(Value::as_u64);
            let length = length.filter(|length| (1..1 << 18).contains(length));
            length.map(|length| length as usize).ok_or_else(|| damaged!("text needs a length, and has {about}"))
        };
        Ok(match name {
            Some("fixed_length_utf32") => Kind::Letters(length()?.div_ceil(4)),
            Some("null_terminated_bytes") => Kind::Bytes(length()?),
            Some("string") => Kind::Text,
            Some("bytes" | "variable_length_bytes") => Kind::Blobs,
            _ => Kind::Number(number.ok_or_else(|| unsupported!("there is no type {about}"))?),
        })
    }

    pub fn dtype(self) -> Result<DType> {
        match self {
            Kind::Number(dtype) => Ok(dtype),
            Kind::Record(_) => Err(argument!("these are records, each field of which has a type of its own")),
            Kind::Blobs => Err(argument!("these are bytes of any length, which tensors cannot have")),
            _ => Err(argument!("this is text, which tensors cannot have")),
        }
    }

    /// Bytes of a value. Text of any length has no such number.
    pub fn size(self) -> Option<usize> {
        match self {
            Kind::Number(dtype) => Some(dtype.size()),
            Kind::Letters(n) => Some(4 * n),
            Kind::Bytes(n) | Kind::Record(n) => Some(n),
            Kind::Text | Kind::Blobs => None,
        }
    }

    /// Bytes of what is swapped in another order of bytes.
    pub fn unit(self) -> usize {
        match self {
            Kind::Number(dtype) => dtype.unit(),
            Kind::Letters(_) => 4,
            _ => 1,
        }
    }

    /// Whether every value has a length of its own.
    pub fn is_any_length(self) -> bool {
        matches!(self, Kind::Text | Kind::Blobs)
    }

    /// The bytes of the value that chunks have which nobody wrote.
    pub fn fill(self, value: &Value) -> Result<Vec<u8>> {
        let size = self.size().unwrap_or(0);
        let Kind::Number(dtype) = self else {
            return match value {
                Value::Null => Ok(vec![0; size]),
                Value::String(text) if text.is_empty() => Ok(vec![0; size]),
                Value::String(text) if self == Kind::Text => Ok(text.clone().into_bytes()),
                Value::String(text) if self == Kind::Letters(text.chars().count().max(size / 4)) => {
                    let mut letters: Vec<_> = text.chars().flat_map(|letter| u32::from(letter).to_ne_bytes()).collect();
                    letters.resize(size, 0);
                    Ok(letters)
                }
                _ => match (self, bytes_of(value)) {
                    (Kind::Blobs, Some(bytes)) => Ok(bytes),
                    (Kind::Bytes(_), Some(mut bytes)) if bytes.len() <= size => {
                        bytes.resize(size, 0);
                        Ok(bytes)
                    }
                    _ => Err(unsupported!("empty text is {value}")),
                },
            };
        };
        if value.is_null() {
            return Ok(vec![0; size]);
        }
        let wrong = || damaged!("the value {value} of empty chunks is no {}", dtype.name());
        // Some writers put numbers in quotation marks. For a bool, nobody knows what that means.
        let quoted = value.as_str().filter(|_| dtype != DType::Bool).and_then(|text| text.trim().parse().ok());
        let quoted = quoted.map(Value::Number);
        let value = quoted.as_ref().unwrap_or(value);
        let float = |value: &Value| match value.as_str().map(|text| text.trim_start_matches(NUMBER)) {
            Some("NaN") => Some(f64::NAN),
            Some("Infinity") => Some(f64::INFINITY),
            Some("-Infinity") => Some(f64::NEG_INFINITY),
            // Its bits, for a NaN that is not the usual one.
            Some(bits) => {
                let bits = u64::from_str_radix(bits.strip_prefix("0x")?, 16).ok()?;
                match dtype.unit() {
                    4 => Some(f64::from(f32::from_bits(bits.try_into().ok()?))),
                    8 => Some(f64::from_bits(bits)),
                    _ if dtype == DType::BFloat16 => Some(bf16::from_bits(bits.try_into().ok()?).to_f64()),
                    _ => Some(f16::from_bits(bits.try_into().ok()?).to_f64()),
                }
            }
            None => value.as_f64(),
        };
        let pair = || match value.as_array().map(Vec::as_slice) {
            Some([real, imaginary]) => Some((float(real)?, float(imaginary)?)),
            _ => float(value).map(|real| (real, 0.0)),
        };
        let whole = || {
            // Some writers put a decimal point behind whole numbers.
            let float = || value.as_f64().filter(|number| number.fract() == 0.0).map(|number| number as i128);
            if value.as_str() == Some("NaT") && dtype == DType::Int64 {
                return Some(i128::from(i64::MIN));
            }
            let whole = value.as_i64().map(i128::from).or(value.as_u64().map(i128::from));
            whole.or_else(float).or(value.as_bool().map(i128::from))
        };
        let bytes = match dtype {
            DType::Float16 => float(value).map(|x| f16::from_f64(x).to_ne_bytes().to_vec()),
            DType::BFloat16 => float(value).map(|x| bf16::from_f64(x).to_ne_bytes().to_vec()),
            DType::Float32 => float(value).map(|x| (x as f32).to_ne_bytes().to_vec()),
            DType::Float64 => float(value).map(|x| x.to_ne_bytes().to_vec()),
            DType::Complex64 => pair().map(|(re, im)| [(re as f32).to_ne_bytes(), (im as f32).to_ne_bytes()].concat()),
            DType::Complex128 => pair().map(|(re, im)| [re.to_ne_bytes(), im.to_ne_bytes()].concat()),
            DType::Bool => whole().map(|x| vec![u8::from(x != 0)]),
            DType::Int8 => whole().and_then(|x| i8::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt8 => whole().and_then(|x| u8::try_from(x).ok()).map(|x| vec![x]),
            DType::Int16 => whole().and_then(|x| i16::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt16 => whole().and_then(|x| u16::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::Int32 => whole().and_then(|x| i32::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt32 => whole().and_then(|x| u32::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::Int64 => whole().and_then(|x| i64::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
            DType::UInt64 => whole().and_then(|x| u64::try_from(x).ok()).map(|x| x.to_ne_bytes().to_vec()),
        };
        bytes.ok_or_else(wrong)
    }
}

impl Kind {
    /// The opposite of [`Kind::fill`]: what a description says about the value with these bytes.
    pub fn describe(self, bytes: &[u8], version: u8) -> Value {
        let dtype = match self {
            Kind::Number(dtype) => dtype,
            Kind::Text => return String::from_utf8_lossy(bytes).into(),
            Kind::Letters(_) => return crate::Form::from(self).text(bytes).into(),
            Kind::Bytes(_) => {
                let end = bytes.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
                return text_of(&bytes[..end]).into();
            }
            _ => return text_of(bytes).into(),
        };
        let numbers = Numbers::here(dtype);
        if numbers.is_complex() {
            let half = Kind::Number(if dtype.unit() == 4 { DType::Float32 } else { DType::Float64 });
            return bytes.chunks(dtype.unit()).map(|bytes| half.describe(bytes, version)).collect();
        }
        let number = with_number!(dtype, T => T::each(bytes, numbers.is_big).next().map(Number::wide));
        match number {
            Some(Wide::Whole(number)) if dtype == DType::Bool => (number != 0).into(),
            Some(Wide::Whole(number)) => i64::try_from(number).map_or_else(|_| (number as u64).into(), Value::from),
            Some(Wide::Real(number)) if number.is_nan() => {
                // One that is not the usual one has its bits.
                let bits = bytes.iter().map(|byte| format!("{byte:02x}"));
                let bits: String = if numbers.is_big { bits.collect() } else { bits.rev().collect() };
                let is_usual = matches!(&*bits, "7e00" | "7fc0" | "7fc00000" | "7ff8000000000000");
                if is_usual || version == 2 { "NaN".into() } else { format!("0x{bits}").into() }
            }
            Some(Wide::Real(f64::INFINITY)) => "Infinity".into(),
            Some(Wide::Real(f64::NEG_INFINITY)) => "-Infinity".into(),
            Some(Wide::Real(number)) => number.into(),
            None => Value::Null,
        }
    }
}

/// A type of times or of durations, of which a file has whole numbers: the one of these, and what it is called with its
/// unit, such as `datetime64[ns]`.
pub fn time(about: &Value) -> Option<(Value, String)> {
    if let Some(name) = about.as_str() {
        let (order, rest) = name.split_at_checked(1)?;
        let (letter, unit) = rest.split_at_checked(2)?;
        let name = match letter {
            "M8" => "datetime64",
            "m8" => "timedelta64",
            _ => return None,
        };
        return Some((format!("{order}i8").into(), format!("{name}{unit}")));
    }
    let name = about.get("name")?.as_str()?.strip_prefix("numpy.")?;
    let unit = about.pointer("/configuration/unit")?.as_str()?;
    let factor = about.pointer("/configuration/scale_factor").and_then(Value::as_u64);
    let factor = factor.filter(|&factor| factor != 1).map_or(String::new(), |factor| factor.to_string());
    let is_known = matches!(name, "datetime64" | "timedelta64");
    is_known.then(|| ("int64".into(), format!("{name}[{factor}{unit}]")))
}

/// Bytes that a description has as text, four letters for three of them, or as a list of numbers.
pub fn bytes_of(value: &Value) -> Option<Vec<u8>> {
    if let Some(numbers) = value.as_array() {
        return numbers.iter().map(|number| u8::try_from(number.as_u64()?).ok()).collect();
    }
    let text = value.as_str()?.trim_end_matches('=');
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3 + 2);
    for letters in text.as_bytes().chunks(4) {
        let mut bits = 0_u32;
        for letter in letters {
            bits = bits << 6 | LETTERS.iter().position(|other| other == letter)? as u32;
        }
        let count = letters.len() * 6 / 8;
        bits <<= 24 - 6 * letters.len();
        bytes.extend_from_slice(&bits.to_be_bytes()[1..1 + count]);
    }
    Some(bytes)
}

/// The same the other way around.
pub fn text_of(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for some in bytes.chunks(3) {
        let bits = some.iter().fold(0, |bits, &byte| bits << 8 | u32::from(byte)) << (8 * (3 - some.len()));
        for i in 0..4 {
            text.push(if i <= some.len() { LETTERS[(bits >> (18 - 6 * i)) as usize & 63].into() } else { '=' });
        }
    }
    text
}

const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_as_text() {
        for (bytes, text) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob~\x7f", "Zm9vYn5/")] {
            assert_eq!(text_of(bytes.as_bytes()), text);
            assert_eq!(bytes_of(&text.into()).unwrap(), bytes.as_bytes());
        }
        assert_eq!(bytes_of(&serde_json::json!([1, 255])), Some(vec![1, 255]));
        assert_eq!(bytes_of(&"a b".into()), None);
        assert_eq!(bytes_of(&serde_json::json!([256])), None);
    }
}
