//! Checksums of chunks.

use bolide_base::Result;
use bolide_codecs::fletcher32;
use serde_json::Value;

use crate::error::damaged;

/// A checksum of four bytes, the lowest one first, in front of the others or behind them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    sum: Sum,
    is_first: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Sum {
    Crc32c,
    Crc32,
    Adler32,
    Fletcher32,
    /// It goes on from a number, and begins with these bytes.
    Lookup3(u32, Vec<u8>),
}

/// Bytes of a checksum.
pub const SIZE: usize = 4;

impl Check {
    /// One of the library numcodecs, if there is one with this name. Zarr 3 has the first one as well.
    pub fn named(name: &str, about: &Value) -> Result<Option<Check>> {
        let (sum, is_first) = match name {
            "crc32c" => (Sum::Crc32c, false),
            "crc32" => (Sum::Crc32, true),
            "adler32" => (Sum::Adler32, true),
            "fletcher32" => (Sum::Fletcher32, false),
            "jenkins_lookup3" => {
                let number = |value: &Value| value.as_u64().and_then(|number| u32::try_from(number).ok());
                let first = about.get("initval").map_or(Some(0), number);
                let bytes = about.get("prefix").and_then(Value::as_array).into_iter().flatten();
                let bytes: Option<Vec<_>> = bytes.map(|byte| number(byte).and_then(|n| u8::try_from(n).ok())).collect();
                let sum = first.zip(bytes).map(|(first, bytes)| Sum::Lookup3(first, bytes));
                (sum.ok_or_else(|| damaged!("a checksum begins with {about}"))?, false)
            }
            _ => return Ok(None),
        };
        let is_first = match about.get("location").and_then(Value::as_str) {
            Some("start") => true,
            Some("end") => false,
            None => is_first,
            Some(other) => return Err(damaged!("a checksum is at the {other}")),
        };
        Ok(Some(Check { sum, is_first }))
    }

    /// The bytes without their checksum, if it is right.
    pub fn checked<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8]> {
        let parts = match self.is_first {
            true => bytes.split_first_chunk().map(|(sum, bytes)| (bytes, sum)),
            false => bytes.split_last_chunk(),
        };
        let (bytes, sum) = parts.ok_or_else(|| damaged!("a chunk is too short for its checksum"))?;
        match self.sum(bytes) == u32::from_le_bytes(*sum) {
            true => Ok(bytes),
            false => Err(damaged!("the checksum of a chunk is wrong")),
        }
    }

    /// Write the bytes and their checksum to `out`, which has room for both.
    pub fn add(&self, bytes: &[u8], out: &mut [u8]) {
        let sum = self.sum(bytes).to_le_bytes();
        let (first, second) = if self.is_first { (&sum[..], bytes) } else { (bytes, &sum[..]) };
        let (to_first, to_second) = out.split_at_mut(first.len());
        to_first.copy_from_slice(first);
        to_second.copy_from_slice(second);
    }

    fn sum(&self, bytes: &[u8]) -> u32 {
        match &self.sum {
            Sum::Crc32c => crc32c::crc32c(bytes),
            Sum::Crc32 => libdeflater::crc32(bytes),
            Sum::Adler32 => {
                let mut sum = libdeflater::Adler32::new();
                sum.update(bytes);
                sum.sum()
            }
            // HDF5 has the words of its chunks the other way around, and numcodecs does the same.
            Sum::Fletcher32 => fletcher32(bytes),
            Sum::Lookup3(first, before) if before.is_empty() => lookup3(bytes, *first),
            Sum::Lookup3(first, before) => lookup3(&[before, bytes].concat(), *first),
        }
    }
}

/// The hash `hashlittle` that Bob Jenkins calls lookup3, which HDF5 has for its descriptions.
fn lookup3(bytes: &[u8], first: u32) -> u32 {
    let start = 0xdead_beef_u32.wrapping_add(bytes.len() as u32).wrapping_add(first);
    let mut state = [start; 3];
    if bytes.is_empty() {
        return start;
    }
    // The last step, which may have fewer bytes, is another one.
    let count = bytes.len().div_ceil(12) - 1;
    let (steps, last) = bytes.split_at(12 * count);
    let add = |state: &mut [u32; 3], bytes: &[u8]| {
        for (i, &byte) in bytes.iter().enumerate() {
            state[i / 4] = state[i / 4].wrapping_add(u32::from(byte) << (8 * (i % 4)));
        }
    };
    for step in steps.chunks(12) {
        add(&mut state, step);
        let [mut a, mut b, mut c] = state;
        for (turn_1, turn_2, turn_3) in [(4, 6, 8), (16, 19, 4)] {
            a = a.wrapping_sub(c) ^ c.rotate_left(turn_1);
            c = c.wrapping_add(b);
            b = b.wrapping_sub(a) ^ a.rotate_left(turn_2);
            a = a.wrapping_add(c);
            c = c.wrapping_sub(b) ^ b.rotate_left(turn_3);
            b = b.wrapping_add(a);
        }
        state = [a, b, c];
    }
    add(&mut state, last);
    let [mut a, mut b, mut c] = state;
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}
