//! What the values of an array are.

use bolide_base::{DType, Result};
use serde_json::Value;

use crate::error::{argument, damaged, unsupported};

/// The types of numbers that Zarr has.
const NUMBERS: [DType; 14] = [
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
            _ => Kind::Number(number.ok_or_else(|| unsupported!("there is no type {about}"))?),
        })
    }

    pub fn dtype(self) -> Result<DType> {
        match self {
            Kind::Number(dtype) => Ok(dtype),
            _ => Err(argument!("this is text, which tensors cannot have")),
        }
    }

    /// Bytes of a value. Text of any length has no such number.
    pub fn size(self) -> Option<usize> {
        match self {
            Kind::Number(dtype) => Some(dtype.size()),
            Kind::Letters(n) => Some(4 * n),
            Kind::Bytes(n) => Some(n),
            Kind::Text => None,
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
                _ => Err(unsupported!("empty text is {value}")),
            };
        };
        if value.is_null() {
            return Ok(vec![0; size]);
        }
        let wrong = || damaged!("the value {value} of empty chunks is no {}", dtype.name());
        let float = |value: &Value| match value.as_str() {
            Some("NaN") => Some(f64::NAN),
            Some("Infinity") => Some(f64::INFINITY),
            Some("-Infinity") => Some(f64::NEG_INFINITY),
            // Its bits, for a NaN that is not the usual one.
            Some(bits) => {
                let bits = u64::from_str_radix(bits.strip_prefix("0x")?, 16).ok()?;
                match dtype.unit() {
                    4 => Some(f64::from(f32::from_bits(bits.try_into().ok()?))),
                    8 => Some(f64::from_bits(bits)),
                    _ => (bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0).then_some(f64::NAN),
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
            DType::Float16 => float(value).map(|x| half(x).to_ne_bytes().to_vec()),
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
            _ => None,
        };
        bytes.ok_or_else(wrong)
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

/// The bits of the closest number with 16 of them.
fn half(number: f64) -> u16 {
    let sign = u16::from(number.is_sign_negative()) << 15;
    let number = number.abs();
    let bits = match number {
        _ if number.is_nan() => 0x7e00,
        // Everything from here on is closer to the next power of two, which is infinite.
        65520.0.. => 0x7c00,
        _ => {
            let exponent = ((number.to_bits() >> 52) as i32 - 1023).max(-14);
            // Ten digits follow the first one. Below 2^-14, there is no first one.
            let digits = (number * 2_f64.powi(10 - exponent)).round_ties_even() as u16;
            // If they are rounded up to 2048, that is the next exponent.
            digits + ((exponent + 14) as u16 * 1024)
        }
    };
    sign | bits
}

/// What 16 bits mean as a number.
#[cfg(any(test, feature = "python"))]
pub fn from_half(bits: u16) -> f64 {
    let (exponent, digits) = (i32::from(bits >> 10 & 31), f64::from(bits & 1023));
    let size = match exponent {
        31 if digits == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        0 => digits * 2_f64.powi(-24),
        _ => (1024.0 + digits) * 2_f64.powi(exponent - 25),
    };
    if bits >> 15 == 1 { -size } else { size }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_of_16_bits() {
        for bits in 0..0x7c00 {
            assert_eq!(half(from_half(bits)), bits);
            assert_eq!(half(-from_half(bits)), bits | 1 << 15);
            // Half way to the next one, the even one wins.
            let next = if bits == 0x7bff { 65536.0 } else { from_half(bits + 1) };
            let middle = (from_half(bits) + next) / 2.0;
            assert_eq!(half(middle), bits + (bits & 1));
            assert_eq!(half(middle.next_down()), bits);
            assert_eq!(half(middle.next_up()), bits + 1);
        }
        assert_eq!(half(f64::INFINITY), 0x7c00);
        assert_eq!(half(f64::NAN), 0x7e00);
    }
}
