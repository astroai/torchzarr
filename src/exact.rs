//! Numbers that become another type by the rules of `cast_value`, which says how to round and what does not fit.

use std::cmp::Ordering;

use bolide_base::{DType, Result};
use serde_json::Value;

use crate::error::damaged;
use crate::kind::Kind;
use crate::numbers::{Number, Numbers, Real, with_number};

/// So many numbers are converted at a time.
const TOGETHER: usize = 512;

/// A number as it is, whatever its type.
#[derive(Clone, Copy, Debug)]
pub enum Wide {
    Whole(i128),
    Real(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rounding {
    ToEven,
    FromZero,
    ToZero,
    Up,
    Down,
}

/// What happens to numbers that are not in the other type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    rounding: Rounding,
    /// Whether those that are too large become the largest. An infinite one is the largest that a float has.
    is_clamped: bool,
    /// Whether they lose their highest bits.
    is_wrapped: bool,
}

impl PartialEq for Wide {
    /// A number that is none is the same as another such.
    fn eq(&self, other: &Wide) -> bool {
        match (self, other) {
            (Wide::Whole(a), Wide::Whole(b)) => a == b,
            (Wide::Real(a), Wide::Real(b)) => a == b || a.is_nan() && b.is_nan(),
            _ => false,
        }
    }
}

impl Wide {
    /// A number of this type as the description of an array has it.
    pub fn parse(dtype: DType, value: &Value) -> Result<Wide> {
        // Numbers can stand there as text, to keep all of their digits.
        let number = value.as_str().and_then(|text| serde_json::from_str(text).ok()).filter(Value::is_number);
        let bytes = Kind::Number(dtype).fill(number.as_ref().unwrap_or(value))?;
        let first = with_number!(dtype, T => T::each(&bytes, cfg!(target_endian = "big")).next().map(Number::wide));
        first.ok_or_else(|| damaged!("{value} is no {}", dtype.name()))
    }

    pub fn float(self) -> f64 {
        match self {
            Wide::Whole(number) => number as f64,
            Wide::Real(number) => number,
        }
    }

    /// Whether it is behind a float, or the same, or before it. A float next to a whole number that is none is whole.
    fn compare(self, other: f64) -> Ordering {
        match self {
            Wide::Whole(number) => number.cmp(&(other as i128)),
            Wide::Real(number) => number.total_cmp(&other),
        }
    }

    /// Compare how far it is from a float below it and from one above.
    fn compare_steps(self, below: f64, above: f64) -> Ordering {
        match self {
            Wide::Whole(number) => (number - below as i128).cmp(&(above as i128 - number)),
            Wide::Real(number) => (number - below).total_cmp(&(above - number)),
        }
    }
}

impl Rules {
    /// Nothing but what the type has.
    pub const STRICT: Rules = Rules { rounding: Rounding::ToEven, is_clamped: false, is_wrapped: false };

    pub fn parse(about: &Value) -> Result<Rules> {
        let rounding = match about.get("rounding").and_then(Value::as_str) {
            Some("nearest-even") | None => Rounding::ToEven,
            Some("nearest-away") => Rounding::FromZero,
            Some("towards-zero") => Rounding::ToZero,
            Some("towards-positive") => Rounding::Up,
            Some("towards-negative") => Rounding::Down,
            Some(other) => return Err(damaged!("nobody knows how to round {other:?}")),
        };
        let out_of_range = about.get("out_of_range").and_then(Value::as_str);
        if !matches!(out_of_range, None | Some("clamp" | "wrap")) {
            return Err(damaged!("numbers that do not fit are treated with {out_of_range:?}"));
        }
        Ok(Rules { rounding, is_clamped: out_of_range == Some("clamp"), is_wrapped: out_of_range == Some("wrap") })
    }

    /// The integer that a number becomes, if it does. `cut` leaves the bits that the type has, and `least` and `most`
    /// are the ends of that.
    pub fn integer(&self, number: Wide, [least, most]: [i128; 2], cut: impl Fn(i128) -> i128) -> Option<i128> {
        let whole = match number {
            Wide::Whole(number) => number,
            Wide::Real(number) if !number.is_finite() => return None,
            Wide::Real(number) => {
                let whole = match self.rounding {
                    Rounding::ToEven => number.round_ties_even(),
                    Rounding::FromZero => number.round(),
                    Rounding::ToZero => number.trunc(),
                    Rounding::Up => number.ceil(),
                    Rounding::Down => number.floor(),
                };
                // Such large ones have no bits that a smaller type has.
                if self.is_wrapped && whole.abs() >= 126_f64.exp2() {
                    return Some(0);
                }
                whole as i128
            }
        };
        match (least..=most).contains(&whole) {
            true => Some(whole),
            false if self.is_wrapped => Some(cut(whole)),
            false => self.is_clamped.then_some(whole.clamp(least, most)),
        }
    }

    /// The float that a number becomes, if it does.
    pub fn real<T: Real>(&self, number: Wide) -> Option<T> {
        let near = T::of(number.float());
        // Behind the largest float comes the next power of 2, and what is between them is rounded like all others.
        let half_of_end = f64::from(T::END - 1).exp2();
        let wide = |near: T| match near.as_() {
            near if near.is_infinite() => near.signum() * half_of_end * 2.0,
            near => near,
        };
        match number {
            Wide::Real(number) if !number.is_finite() => return Some(near),
            _ if number.float().abs() / 2.0 >= half_of_end => return self.is_clamped.then_some(near),
            _ => {}
        }
        // It is a float, or it lies between two of them.
        let (below, above) = match number.compare(wide(near)) {
            Ordering::Equal => (near, near),
            Ordering::Greater => (near, near.next(true)),
            Ordering::Less => (near.next(false), near),
        };
        let is_negative = number.float() < 0.0;
        let is_up = match (self.rounding, number.compare_steps(wide(below), wide(above))) {
            (Rounding::Up, _) => true,
            (Rounding::Down, _) => false,
            (Rounding::ToZero, _) => is_negative,
            (_, Ordering::Less) => false,
            (_, Ordering::Greater) => true,
            (Rounding::FromZero, Ordering::Equal) => !is_negative,
            (Rounding::ToEven, Ordering::Equal) => above.is_even(),
        };
        let found = if is_up { above } else { below };
        (self.is_clamped || !found.as_().is_infinite()).then_some(found)
    }
}

/// Convert numbers by these rules. A number that is the first of a pair becomes the second.
pub fn convert(
    from: Numbers,
    bytes: &[u8],
    to: Numbers,
    out: &mut [u8],
    rules: &Rules,
    map: &[[Wide; 2]],
) -> Result<()> {
    let (mut wide, mut wrong) = (Vec::with_capacity(TOGETHER), None);
    for (bytes, out) in bytes.chunks(TOGETHER * from.size()).zip(out.chunks_mut(TOGETHER * to.size())) {
        wide.clear();
        with_number!(from.dtype, T => wide.extend(T::each(bytes, from.is_big).map(Number::wide)));
        with_number!(to.dtype, T => {
            let numbers = wide.iter().map(|&number| {
                let mapped = map.iter().find(|[key, _]| *key == number).map(|[_, value]| *value);
                let found = T::by(rules, mapped.unwrap_or(number));
                if found.is_none() {
                    wrong = Some(number);
                }
                found.unwrap_or_default()
            });
            T::put(numbers, to.is_big, out);
        });
        if let Some(number) = wrong {
            return Err(damaged!("no {} is {}, which cast_value should make of it", to.dtype.name(), number.float()));
        }
    }
    Ok(())
}
