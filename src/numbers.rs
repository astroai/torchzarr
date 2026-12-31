//! Numbers in the bytes of a chunk, and how they become numbers of another type.

use bolide_base::{DType, Result};
use half::{bf16, f16};
use num_traits::AsPrimitive;
use serde_json::Value;

use crate::error::unsupported;
use crate::exact::{Rules, Wide};
use crate::kind::{self, Kind};

/// The type of some numbers, and the order of their bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Numbers {
    pub dtype: DType,
    pub is_big: bool,
}

/// A real number that a chunk can hold.
pub trait Number: Copy + Default + PartialEq + PartialOrd + 'static {
    /// Those in some bytes, one after the other.
    fn each(bytes: &[u8], is_big: bool) -> impl Iterator<Item = Self>;

    /// Write them to `out`, until one of the two ends.
    fn put(numbers: impl Iterator<Item = Self>, is_big: bool, out: &mut [u8]);

    /// Change numbers whose bytes are in the order of this machine.
    fn change(bytes: &mut [u8], change: impl FnMut(Self) -> Self) {
        Self::change_all(bytes, cfg!(target_endian = "big"), change);
    }

    fn change_all(bytes: &mut [u8], is_big: bool, change: impl FnMut(Self) -> Self);

    fn plus(self, other: Self) -> Self;

    fn minus(self, other: Self) -> Self;

    fn wide(self) -> Wide;

    /// The one that a number becomes by these rules, if there is one.
    fn by(rules: &Rules, number: Wide) -> Option<Self>;
}

/// One that has digits behind the point.
pub trait Real: Number + AsPrimitive<f64> {
    /// The largest one is just below this power of 2.
    const END: i32;

    fn of(number: f64) -> Self;

    fn times(self, other: Self) -> Self;

    fn over(self, other: Self) -> Self;

    /// To the closest whole number, or to the even one of two.
    fn whole(self) -> Self;

    /// The next one, up or down.
    fn next(self, is_up: bool) -> Self;

    /// Whether its last bit is 0.
    fn is_even(self) -> bool;
}

macro_rules! numbers {
    ($($number:ty: $plus:expr, $minus:expr, $wide:expr, $by:expr;)*) => {
        $(impl Number for $number {
            #[inline]
            fn each(bytes: &[u8], is_big: bool) -> impl Iterator<Item = Self> {
                let number = move |&bytes: &_| match is_big {
                    true => <$number>::from_be_bytes(bytes),
                    false => <$number>::from_le_bytes(bytes),
                };
                bytes.as_chunks().0.iter().map(number)
            }

            #[inline]
            fn put(numbers: impl Iterator<Item = Self>, is_big: bool, out: &mut [u8]) {
                for (out, number) in out.as_chunks_mut().0.iter_mut().zip(numbers) {
                    *out = if is_big { number.to_be_bytes() } else { number.to_le_bytes() };
                }
            }

            #[inline]
            fn change_all(bytes: &mut [u8], is_big: bool, mut change: impl FnMut(Self) -> Self) {
                for bytes in bytes.as_chunks_mut().0 {
                    *bytes = match is_big {
                        true => change(<$number>::from_be_bytes(*bytes)).to_be_bytes(),
                        false => change(<$number>::from_le_bytes(*bytes)).to_le_bytes(),
                    };
                }
            }

            #[inline]
            fn plus(self, other: Self) -> Self {
                $plus(self, other)
            }

            #[inline]
            fn minus(self, other: Self) -> Self {
                $minus(self, other)
            }

            #[inline]
            fn wide(self) -> Wide {
                $wide(self)
            }

            #[inline]
            fn by(rules: &Rules, number: Wide) -> Option<Self> {
                $by(rules, number)
            }
        })*
    };
}

macro_rules! integers {
    ($($number:ident)*) => {
        numbers! {
            $($number: $number::wrapping_add, $number::wrapping_sub, |x| Wide::Whole(x as i128), |rules: &Rules, x| {
                let ends = [$number::MIN as i128, $number::MAX as i128];
                rules.integer(x, ends, |x| x as $number as i128).map(|x| x as $number)
            };)*
        }
    };
}

macro_rules! reals {
    ($($number:ident($bits:ident), $end:literal, $of:expr, $whole:expr;)*) => {
        numbers! { $($number: |a, b| a + b, |a, b| a - b, |x: $number| Wide::Real(x.as_()), Rules::real;)* }
        $(impl Real for $number {
            const END: i32 = $end;

            #[inline]
            fn of(number: f64) -> Self {
                $of(number)
            }

            #[inline]
            fn times(self, other: Self) -> Self {
                self * other
            }

            #[inline]
            fn over(self, other: Self) -> Self {
                self / other
            }

            #[inline]
            fn whole(self) -> Self {
                $whole(self)
            }

            fn next(self, is_up: bool) -> Self {
                let (bits, sign) = (self.to_bits(), 1 << ($bits::BITS - 1));
                $number::from_bits(match (bits & !sign, bits & sign != 0) {
                    (0, _) => if is_up { 1 } else { sign | 1 },
                    // Away from zero, the bits count up.
                    (_, is_negative) if is_negative != is_up => bits + 1,
                    _ => bits - 1,
                })
            }

            fn is_even(self) -> bool {
                self.to_bits() & 1 == 0
            }
        })*
    };
}

integers! { u8 i8 u16 i16 u32 i32 u64 i64 }
reals! {
    f16(u16), 16, f16::from_f64, |x: f16| f16::from_f32(x.to_f32().round_ties_even());
    bf16(u16), 128, bf16::from_f64, |x: bf16| bf16::from_f32(x.to_f32().round_ties_even());
    f32(u32), 128, |x| x as f32, f32::round_ties_even;
    f64(u64), 1024, |x| x, f64::round_ties_even;
}

/// Do something with the type of Rust for a type of real numbers. That of a truth is a byte.
macro_rules! with_number {
    ($dtype:expr, $number:ident => $body:expr) => {{
        use bolide_base::DType;
        macro_rules! with {
            ($rust:ty) => {{
                type $number = $rust;
                $body
            }};
        }
        match $dtype {
            DType::Bool | DType::UInt8 => with!(u8),
            DType::Int8 => with!(i8),
            DType::UInt16 => with!(u16),
            DType::Int16 => with!(i16),
            DType::UInt32 => with!(u32),
            DType::Int32 => with!(i32),
            DType::UInt64 => with!(u64),
            DType::Int64 => with!(i64),
            DType::Float16 => with!(half::f16),
            DType::BFloat16 => with!(half::bf16),
            DType::Float32 | DType::Complex64 => with!(f32),
            DType::Float64 | DType::Complex128 => with!(f64),
        }
    }};
}

/// The same for numbers with digits behind the point. There is another answer for all others.
macro_rules! with_real {
    ($dtype:expr, $number:ident => $body:expr, $other:expr) => {{
        use bolide_base::DType;
        macro_rules! with {
            ($rust:ty) => {{
                type $number = $rust;
                $body
            }};
        }
        match $dtype {
            DType::Float16 => with!(half::f16),
            DType::BFloat16 => with!(half::bf16),
            DType::Float32 => with!(f32),
            DType::Float64 => with!(f64),
            _ => $other,
        }
    }};
}

pub(crate) use {with_number, with_real};

impl Numbers {
    /// As this machine has them.
    pub fn here(dtype: DType) -> Numbers {
        Numbers { dtype, is_big: cfg!(target_endian = "big") }
    }

    /// From a name that NumPy takes, such as `<f4`, `f4` or `float32`. A time is a whole number.
    pub fn named(name: &str) -> Result<Numbers> {
        if let Some(dtype) = DType::named(name) {
            return Ok(Numbers::here(dtype));
        }
        let has_order = name.starts_with(['<', '>', '|', '=']);
        let name = if has_order { name } else { &format!("={name}") };
        let time = kind::time(&Value::from(name)).and_then(|(whole, _)| whole.as_str().map(str::to_owned));
        let name = time.as_deref().unwrap_or(name);
        let (order, letters) = name.split_at_checked(1).unwrap_or_default();
        let is_here = order == "=";
        match Kind::version_2(&if is_here { format!("|{letters}") } else { name.to_owned() })? {
            (Kind::Number(dtype), is_swapped) => {
                let here = Numbers::here(dtype);
                Ok(Numbers { is_big: here.is_big != (is_swapped && !is_here), ..here })
            }
            _ => Err(unsupported!("a filter has values of the type {name:?}, which are no numbers")),
        }
    }

    pub fn size(self) -> usize {
        self.dtype.size()
    }

    /// Whether their bytes have another order than those of this machine.
    pub fn is_swapped(self) -> bool {
        self.is_big != cfg!(target_endian = "big") && self.dtype.unit() > 1
    }

    pub fn is_complex(self) -> bool {
        matches!(self.dtype, DType::Complex64 | DType::Complex128)
    }

    pub fn is_real(self) -> bool {
        with_real!(self.dtype, T => { let _ = T::default(); true }, false)
    }

    /// The type in which NumPy adds up numbers of these two types, of which this one is no integer.
    pub fn wider(self, other: Numbers) -> Numbers {
        // An integer needs more digits than a float of the same size has.
        let size = |numbers: Numbers| match numbers.dtype.unit() {
            unit if numbers.is_real() || numbers.is_complex() => unit,
            unit => (2 * unit).min(8),
        };
        Numbers::here(match (size(self).max(size(other)), self.is_complex()) {
            _ if self.dtype == other.dtype => self.dtype,
            (2, _) if other.is_real() => DType::Float32,
            (2, _) => self.dtype,
            (4, false) => DType::Float32,
            (_, false) => DType::Float64,
            (4, true) => DType::Complex64,
            (_, true) => DType::Complex128,
        })
    }
}

/// Convert numbers the way NumPy does it: to the closest one, without the digits behind the point, or without the
/// highest bits. Both are complex, or none of them.
pub fn cast(from: Numbers, bytes: &[u8], to: Numbers, out: &mut [u8]) {
    if from == to {
        return out.copy_from_slice(bytes);
    }
    with_number!(from.dtype, From => with_number!(to.dtype, To => {
        // Any byte but 0 is true.
        let is_truth = [from, to].map(|numbers| numbers.dtype == DType::Bool);
        let numbers = From::each(bytes, from.is_big);
        match is_truth {
            [false, false] => To::put(numbers.map(|number| number.as_()), to.is_big, out),
            [true, false] => {
                let numbers = numbers.map(|number| u8::from(number != From::default()));
                To::put(numbers.map(|number| number.as_()), to.is_big, out)
            }
            _ => u8::put(numbers.map(|number| u8::from(number != From::default())), to.is_big, out),
        }
    }));
}

/// Give every word of so many bytes its bytes in the other order.
pub fn swap(bytes: &mut [u8], unit: usize) {
    match unit {
        2 => bytes.as_chunks_mut::<2>().0.iter_mut().for_each(|value| value.reverse()),
        4 => bytes.as_chunks_mut::<4>().0.iter_mut().for_each(|value| value.reverse()),
        8 => bytes.as_chunks_mut::<8>().0.iter_mut().for_each(|value| value.reverse()),
        _ => {}
    }
}
