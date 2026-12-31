//! Filters, which change the numbers of a chunk before their bytes are packed.

use bolide_base::{DType, Result};
use serde_json::Value;

use crate::error::{argument, damaged, unsupported};
use crate::exact::{Rules, Wide, convert};
use crate::numbers::{Number, Numbers, Real, cast, swap, with_number, with_real};

/// One filter: what the numbers were before it, what they are in the file, and what it does.
#[derive(Clone, Debug, PartialEq)]
pub struct Filter {
    pub values: Numbers,
    pub stored: Numbers,
    change: Change,
}

#[derive(Clone, Debug, PartialEq)]
enum Change {
    /// Another type.
    Cast,
    /// Every number without the one before.
    Delta,
    /// `(x - offset) * scale`, and that to the closest whole number.
    Scaled { offset: Value, scale: Value },
    /// The same as Zarr 3 has it: without another type, and an integer has to come out of it as it was.
    Exactly { offset: Wide, scale: Wide },
    /// Only this many bits behind the first digit.
    Round(u64),
    /// Multiples of one over this.
    Quantize(f64),
    /// Truths with one bit each, the highest bit of a byte first. In front is how many bits the last byte has too many.
    Bits,
    /// Another type for which nothing gets lost unnoticed. What becomes something else first is in the lists.
    Exact { rules: Rules, encode: Vec<[Wide; 2]>, decode: Vec<[Wide; 2]> },
}

/// So many numbers are changed at a time, because they stay close to the processor.
const TOGETHER: usize = 512;

impl Filter {
    /// Whether there is a filter with this name in the library numcodecs.
    pub fn is_known(name: &str) -> bool {
        matches!(name, "astype" | "bitround" | "delta" | "fixedscaleoffset" | "packbits" | "quantize")
    }

    /// One of the library numcodecs, for numbers of this type.
    pub fn numcodecs(name: &str, about: &Value, numbers: Option<Numbers>) -> Result<Filter> {
        let missing = || damaged!("the filter {name} does not say what its values are");
        let named = |key: &str| about.get(key).and_then(Value::as_str).map(Numbers::named).transpose();
        let values = named(if name == "astype" { "decode_dtype" } else { "dtype" })?;
        let values = values.or(numbers).or((name == "packbits").then(|| Numbers::here(DType::Bool)));
        let values = values.ok_or_else(missing)?;
        let stored = named(if name == "astype" { "encode_dtype" } else { "astype" })?.unwrap_or(values);
        let number = |key: &str| match about.get(key) {
            Some(number) if number.is_number() => Ok(number.clone()),
            other => Err(damaged!("the filter {name} has the {key} {other:?}")),
        };
        let change = match name {
            "astype" => Change::Cast,
            "delta" => Change::Delta,
            "fixedscaleoffset" => Change::Scaled { offset: number("offset")?, scale: number("scale")? },
            "bitround" => {
                let bits = number("keepbits")?;
                Change::Round(bits.as_u64().ok_or_else(|| damaged!("bitround keeps {bits} bits"))?)
            }
            "quantize" => {
                // This is what numcodecs does with the digits.
                let exponent = (10_f64).powf(-number("digits")?.as_f64().unwrap_or_default()).log10();
                let exponent = if exponent < 0.0 { exponent.floor() } else { exponent.ceil() };
                Change::Quantize(10_f64.powf(-exponent).log2().ceil().exp2())
            }
            "packbits" => Change::Bits,
            _ => return Err(unsupported!("chunks are written with {name}, which this version does not read")),
        };
        let filter = match change {
            Change::Bits => Filter { values: Numbers::here(DType::Bool), stored: Numbers::here(DType::UInt8), change },
            Change::Round(_) => Filter { values, stored: values, change },
            _ => Filter { values, stored, change },
        };
        filter.checked(name)
    }

    /// `scale_offset` of Zarr 3.
    pub fn scale_offset(about: &Value, numbers: Option<Numbers>) -> Result<Filter> {
        let values = numbers.ok_or_else(|| damaged!("scale_offset is for numbers"))?;
        let number = |key, usual: i64| Wide::parse(values.dtype, about.get(key).unwrap_or(&usual.into()));
        let (offset, scale) = (number("offset", 0)?, number("scale", 1)?);
        if scale == Wide::Whole(0) {
            return Err(damaged!("numbers are multiplied by 0"));
        }
        Filter { values, stored: values, change: Change::Exactly { offset, scale } }.checked("scale_offset")
    }

    /// `cast_value` of Zarr 3.
    pub fn cast_value(about: &Value, numbers: Option<Numbers>) -> Result<Filter> {
        let values = numbers.ok_or_else(|| damaged!("cast_value is for numbers"))?;
        let name = about.get("data_type").and_then(Value::as_str).unwrap_or_default();
        let dtype = DType::named(name).ok_or_else(|| unsupported!("there is no type {name:?}"))?;
        let stored = Numbers::here(dtype);
        let map = |direction: &str, from: Numbers, to: Numbers| {
            let pairs = about.pointer(&format!("/scalar_map/{direction}")).and_then(Value::as_array);
            let pair = |pair: &Value| match pair.as_array().map(Vec::as_slice) {
                Some([key, value]) => Ok([Wide::parse(from.dtype, key)?, Wide::parse(to.dtype, value)?]),
                _ => Err(damaged!("cast_value makes {pair} of something")),
            };
            pairs.into_iter().flatten().map(pair).collect::<Result<Vec<_>>>()
        };
        let change = Change::Exact {
            rules: Rules::parse(about)?,
            encode: map("encode", values, stored)?,
            decode: map("decode", stored, values)?,
        };
        Filter { values, stored, change }.checked("cast_value")
    }

    /// Refuse types that the filter is not for.
    fn checked(self, name: &str) -> Result<Filter> {
        let Filter { values, stored, change } = &self;
        let has_whole = [values, stored].iter().any(|numbers| !numbers.is_real());
        let has_complex = [values, stored].iter().any(|numbers| numbers.is_complex());
        let has_truth = [values, stored].iter().any(|numbers| numbers.dtype == DType::Bool);
        let is_possible = match change {
            Change::Cast => values.is_complex() == stored.is_complex(),
            Change::Delta => values.is_complex() == stored.is_complex() && !has_truth,
            Change::Quantize(_) => !has_whole,
            Change::Scaled { .. } | Change::Exactly { .. } | Change::Exact { .. } => !has_complex && !has_truth,
            Change::Round(_) | Change::Bits => true,
        };
        if !is_possible {
            let (values, stored) = (values.dtype.name(), stored.dtype.name());
            return Err(unsupported!("the filter {name} makes {stored} of {values}"));
        }
        Ok(self)
    }

    /// The bytes of the numbers in the file have the other order.
    pub fn turn(&mut self) {
        self.stored.is_big = !self.stored.is_big;
    }

    /// Whether the numbers in the file are already those that somebody wants.
    pub fn is_done(&self) -> bool {
        matches!(self.change, Change::Cast | Change::Round(_) | Change::Quantize(_)) && self.values == self.stored
    }

    /// The bytes that so many bytes of values become.
    pub fn stored_bytes(&self, bytes: usize) -> usize {
        match self.change {
            Change::Bits => 1 + bytes.div_ceil(8),
            _ => bytes / self.values.size() * self.stored.size(),
        }
    }

    /// Undo it, and say how many bytes the values have.
    pub fn decode(&self, bytes: &[u8], out: &mut [u8]) -> Result<usize> {
        if let Change::Bits = self.change {
            return unpack_bits(bytes, out);
        }
        let count = bytes.len() / self.stored.size();
        let room = out.get_mut(..count * self.values.size()).filter(|_| bytes.len().is_multiple_of(self.stored.size()));
        let out = room.ok_or_else(|| damaged!("a chunk has {} bytes before a filter", bytes.len()))?;
        let work = match &self.change {
            Change::Scaled { .. } => self.work(self.stored),
            // Whole numbers go around at their ends, and come back in the same way.
            Change::Delta if self.values.is_real() || self.values.is_complex() => self.values.wider(self.stored),
            _ => Numbers::here(self.values.dtype),
        };
        if let Change::Exact { rules, decode, .. } = &self.change {
            convert(self.stored, bytes, self.values, out, rules, decode)?;
            return Ok(out.len());
        }
        let mut last = [0; 16];
        each(self.stored, bytes, work, self.values, out, |part| {
            match &self.change {
                Change::Delta => sum(work, part, &mut last),
                Change::Scaled { offset, scale } => with_real!(work.dtype, T => {
                    let (offset, scale) = (T::of(float(offset)), T::of(float(scale)));
                    T::change(part, |number| number.over(scale).plus(offset));
                }, unreachable!("the work is done with real numbers")),
                Change::Exactly { offset, scale } => return unscale(work, part, *offset, *scale),
                _ => {}
            }
            Ok(())
        })?;
        Ok(out.len())
    }

    /// Do it, for `out` with as many bytes as [`Filter::stored_bytes`] says.
    pub fn encode(&self, bytes: &[u8], out: &mut [u8]) -> Result<()> {
        if !bytes.len().is_multiple_of(self.values.size()) {
            return Err(argument!("a filter for {} got {} bytes", self.values.dtype.name(), bytes.len()));
        }
        if let Change::Bits = self.change {
            pack_bits(bytes, out);
            return Ok(());
        }
        let work = match &self.change {
            // Whole numbers stay whole, because not all of them are a float.
            Change::Scaled { offset, scale } if offset.is_i64() && scale.is_i64() && !self.values.is_real() => {
                Numbers::here(DType::Int64)
            }
            Change::Scaled { .. } => self.work(self.values),
            _ => Numbers::here(self.values.dtype),
        };
        if let Change::Exact { rules, encode, .. } = &self.change {
            return convert(self.values, bytes, self.stored, out, rules, encode);
        }
        let mut last = [0; 16];
        each(self.values, bytes, work, self.stored, out, |part| {
            match &self.change {
                Change::Delta => differences(work, part, &mut last),
                Change::Scaled { offset, scale } => with_real!(work.dtype, T => {
                    let (offset, scale) = (T::of(float(offset)), T::of(float(scale)));
                    T::change(part, |number| number.minus(offset).times(scale).whole());
                }, {
                    let (offset, scale) = (offset.as_i64().unwrap_or(0), scale.as_i64().unwrap_or(1));
                    i64::change(part, |number| number.wrapping_sub(offset).wrapping_mul(scale));
                }),
                Change::Exactly { offset, scale } => return rescale(work, part, *offset, *scale),
                Change::Round(bits) => return round(work, part, *bits),
                Change::Quantize(scale) => with_real!(work.dtype, T => {
                    let scale = T::of(*scale);
                    T::change(part, |number| scale.times(number).whole().over(scale));
                }, unreachable!("only real numbers are quantized")),
                _ => {}
            }
            Ok(())
        })
    }

    /// The type in which NumPy divides and multiplies these numbers.
    fn work(&self, numbers: Numbers) -> Numbers {
        Numbers::here(if numbers.is_real() { numbers.dtype } else { DType::Float64 })
    }
}

/// Bring numbers to the type `work`, some at a time, change them there, and bring them to the type `to`.
fn each(
    from: Numbers,
    bytes: &[u8],
    work: Numbers,
    to: Numbers,
    out: &mut [u8],
    mut change: impl FnMut(&mut [u8]) -> Result<()>,
) -> Result<()> {
    let mut room = [0; TOGETHER * 16];
    for (bytes, out) in bytes.chunks(TOGETHER * from.size()).zip(out.chunks_mut(TOGETHER * to.size())) {
        if work.dtype == to.dtype {
            cast(from, bytes, work, out);
            change(out)?;
            if to.is_swapped() {
                swap(out, to.dtype.unit());
            }
        } else {
            let room = &mut room[..bytes.len() / from.size() * work.size()];
            cast(from, bytes, work, room);
            change(room)?;
            cast(work, room, to, out);
        }
    }
    Ok(())
}

/// A number of the description, which is one.
fn float(number: &Value) -> f64 {
    number.as_f64().unwrap_or_default()
}

/// Add to every number all those before it. `last` is the last sum, or the last two for complex numbers.
fn sum(numbers: Numbers, bytes: &mut [u8], last: &mut [u8; 16]) {
    let here = Numbers::here(numbers.dtype).is_big;
    with_number!(numbers.dtype, T => {
        if numbers.is_complex() {
            let mut sums: [T; 2] = pair(last);
            let mut i = 0;
            T::change(bytes, |number| {
                i ^= 1;
                sums[i ^ 1] = sums[i ^ 1].plus(number);
                sums[i ^ 1]
            });
            T::put(sums.into_iter(), here, last);
        } else {
            let [mut sum, _]: [T; 2] = pair(last);
            T::change(bytes, |number| {
                sum = sum.plus(number);
                sum
            });
            T::put(Some(sum).into_iter(), here, last);
        }
    })
}

/// Take from every number the one before.
fn differences(numbers: Numbers, bytes: &mut [u8], last: &mut [u8; 16]) {
    let here = Numbers::here(numbers.dtype).is_big;
    with_number!(numbers.dtype, T => {
        let mut before: [T; 2] = pair(last);
        // Those of complex numbers alternate.
        let step = usize::from(numbers.is_complex());
        let mut i = 0;
        T::change(bytes, |number| {
            let difference = number.minus(before[i]);
            before[i] = number;
            i ^= step;
            difference
        });
        T::put(before.into_iter(), here, last);
    })
}

/// The first two numbers.
fn pair<T: Number>(bytes: &[u8; 16]) -> [T; 2] {
    let mut numbers = T::each(bytes, cfg!(target_endian = "big"));
    [numbers.next().unwrap_or_default(), numbers.next().unwrap_or_default()]
}

/// Leave only some of the bits behind the first digit, and round to them. This is what numcodecs does with the bits.
fn round(numbers: Numbers, bytes: &mut [u8], kept: u64) -> Result<()> {
    macro_rules! round {
        ($bits:ty, $digits:literal) => {{
            let dropped = $digits as u64 - kept.min($digits);
            if dropped > 0 && kept <= $digits {
                <$bits>::change(bytes, |bits| {
                    let half = (1 << (dropped - 1)) - 1;
                    bits.wrapping_add((bits >> dropped & 1) + half) & (<$bits>::MAX << dropped)
                });
            }
            $digits
        }};
    }
    let most = match numbers.dtype {
        DType::Float16 => round!(u16, 10),
        DType::Float32 => round!(u32, 23),
        DType::Float64 => round!(u64, 52),
        dtype => return Err(argument!("bitround is not for {}", dtype.name())),
    };
    if kept > most {
        return Err(argument!("bitround keeps {kept} bits, and {} has only {most}", numbers.dtype.name()));
    }
    Ok(())
}

/// `x / scale + offset` in the type of the numbers, where nothing may get lost of an integer.
fn unscale(numbers: Numbers, bytes: &mut [u8], offset: Wide, scale: Wide) -> Result<()> {
    if let (Wide::Whole(offset), Wide::Whole(scale)) = (offset, scale) {
        return whole(numbers, bytes, |number| {
            (number % scale == 0).then(|| (number / scale).checked_add(offset)).flatten()
        });
    }
    with_real!(numbers.dtype, T => {
        let (offset, scale) = (T::of(offset.float()), T::of(scale.float()));
        T::change(bytes, |number| number.over(scale).plus(offset));
    }, unreachable!("all others are whole"));
    Ok(())
}

/// `(x - offset) * scale` in the same way.
fn rescale(numbers: Numbers, bytes: &mut [u8], offset: Wide, scale: Wide) -> Result<()> {
    if let (Wide::Whole(offset), Wide::Whole(scale)) = (offset, scale) {
        return whole(numbers, bytes, |number| (number - offset).checked_mul(scale));
    }
    with_real!(numbers.dtype, T => {
        let (offset, scale) = (T::of(offset.float()), T::of(scale.float()));
        T::change(bytes, |number| number.minus(offset).times(scale));
    }, unreachable!("all others are whole"));
    Ok(())
}

/// Change integers, each of which has to be one of the same type again.
fn whole(numbers: Numbers, bytes: &mut [u8], change: impl Fn(i128) -> Option<i128>) -> Result<()> {
    let mut is_right = true;
    with_number!(numbers.dtype, T => T::change(bytes, |number| {
        let Wide::Whole(before) = number.wide() else { return number };
        let after = change(before).and_then(|number| T::by(&Rules::STRICT, Wide::Whole(number)));
        is_right &= after.is_some();
        after.unwrap_or(number)
    }));
    match is_right {
        true => Ok(()),
        false => Err(damaged!("scale_offset gives something that is no {}", numbers.dtype.name())),
    }
}

fn unpack_bits(bytes: &[u8], out: &mut [u8]) -> Result<usize> {
    let (&spare, bytes) = bytes.split_first().ok_or_else(|| damaged!("a chunk has no bits"))?;
    let count = (8 * bytes.len()).checked_sub(spare.into());
    let out = count.and_then(|count| out.get_mut(..count)).filter(|_| spare < 8);
    let out = out.ok_or_else(|| damaged!("a chunk has {} bytes of bits, and {spare} too many", bytes.len()))?;
    for (out, byte) in out.chunks_mut(8).zip(bytes) {
        for (i, out) in out.iter_mut().enumerate() {
            *out = byte >> (7 - i) & 1;
        }
    }
    Ok(out.len())
}

fn pack_bits(bytes: &[u8], out: &mut [u8]) {
    out[0] = (bytes.len().next_multiple_of(8) - bytes.len()) as u8;
    for (out, truths) in out[1..].iter_mut().zip(bytes.chunks(8)) {
        *out = truths.iter().enumerate().fold(0, |byte, (i, &truth)| byte | u8::from(truth != 0) << (7 - i));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What comes out of a filter for some numbers, and what becomes of that.
    fn there_and_back<T: Number, S: Number>(name: &str, about: &str, numbers: &[T], stored: &[S]) -> Vec<T> {
        let about = serde_json::from_str(about).unwrap();
        let filter = Filter::numcodecs(name, &about, None).unwrap();
        let mut bytes = vec![0; numbers.len() * filter.values.size()];
        T::put(numbers.iter().copied(), filter.values.is_big, &mut bytes);
        let mut packed = vec![0; filter.stored_bytes(bytes.len())];
        filter.encode(&bytes, &mut packed).unwrap();
        assert!(S::each(&packed, filter.stored.is_big).eq(stored.iter().copied()), "{name}");
        assert_eq!(filter.decode(&packed, &mut bytes).unwrap(), bytes.len());
        T::each(&bytes, filter.values.is_big).collect()
    }

    #[test]
    fn filters_as_numcodecs_describes_them() {
        let numbers: Vec<i16> = (0..10).map(|i| 100 + 2 * i).collect();
        let stored = [100_i8, 2, 2, 2, 2, 2, 2, 2, 2, 2];
        assert_eq!(there_and_back("delta", r#"{"dtype": ">i2", "astype": "i1"}"#, &numbers, &stored), numbers);

        let numbers: Vec<f64> = (0..10).map(|i| 1000.0 + f64::from(i) / 9.0).collect();
        let about = r#"{"offset": 1000, "scale": 10, "dtype": "f8", "astype": "u1"}"#;
        let back = there_and_back("fixedscaleoffset", about, &numbers, &[0_u8, 1, 2, 3, 4, 6, 7, 8, 9, 10]);
        assert_eq!(back[5], 1000.6);

        let numbers: Vec<f64> = (0..10).map(|i| f64::from(i) / 9.0).collect();
        let stored = [0.0, 0.125, 0.25, 0.3125, 0.4375, 0.5625, 0.6875, 0.75, 0.875, 1.0];
        assert_eq!(there_and_back("quantize", r#"{"digits": 1, "dtype": "f8"}"#, &numbers, &stored), stored);

        assert_eq!(there_and_back("packbits", "{}", &[1_u8, 0, 0, 1], &[4_u8, 144]), [1, 0, 0, 1]);
    }

    #[test]
    fn bits_that_are_not_there() {
        for bytes in [&[][..], &[8, 1], &[1], &[0, 1, 2]] {
            assert!(unpack_bits(bytes, &mut [0; 8]).is_err(), "{bytes:?}");
        }
    }
}
