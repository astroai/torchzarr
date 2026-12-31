//! Tables of FlatBuffers and values of FlexBuffers, read where they lie. Icechunk describes its stores with them.
//!
//! A place in such a file says where another one is, and a wrong one can lead anywhere. So nothing is taken for granted:
//! what is not in the file is an error.

use std::cmp::Ordering;

use bolide_base::{Error, Result};

use crate::error::damaged;

/// A table: some fields, of which any can be missing. They have numbers.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    all: &'a [u8],
    at: usize,
    /// For each field, how far behind the begin of the table it is, or 0 if it is not there.
    fields: &'a [[u8; 2]],
}

/// A list of tables.
#[derive(Clone, Copy)]
pub struct Tables<'a> {
    all: &'a [u8],
    /// Where the first of the places is that lead to them.
    at: usize,
    count: usize,
}

fn cut() -> Error {
    damaged!("a table leads to a place that is not in its file")
}

/// Bytes from a place on, which can be anywhere.
fn some(all: &[u8], at: usize, count: usize) -> Result<&[u8]> {
    at.checked_add(count).and_then(|end| all.get(at..end)).ok_or_else(cut)
}

fn fixed<const N: usize>(all: &[u8], at: usize) -> Result<[u8; N]> {
    all.get(at..).and_then(|bytes| bytes.first_chunk()).copied().ok_or_else(cut)
}

/// The place that the number at a place leads to.
fn follow(all: &[u8], at: usize) -> Result<usize> {
    let far = u32::from_le_bytes(fixed(all, at)?);
    at.checked_add(far as usize).ok_or_else(cut)
}

impl<'a> Table<'a> {
    /// The table that has all the others.
    pub fn root(all: &'a [u8]) -> Result<Table<'a>> {
        Table::at(all, follow(all, 0)?)
    }

    /// The table at a [place](Table::place) in the same bytes.
    pub fn at(all: &'a [u8], at: usize) -> Result<Table<'a>> {
        let back = i32::from_le_bytes(fixed(all, at)?);
        let list = usize::try_from(at as i64 - i64::from(back)).map_err(|_| cut())?;
        let size = usize::from(u16::from_le_bytes(fixed(all, list)?));
        let fields = some(all, list, size)?.get(4..).ok_or_else(cut)?;
        Ok(Table { all, at, fields: fields.as_chunks().0 })
    }

    /// Where it is in its bytes.
    pub fn place(&self) -> usize {
        self.at
    }

    fn field(&self, number: usize) -> Option<usize> {
        let far = self.fields.get(number).map(|far| u16::from_le_bytes(*far))?;
        (far > 0).then(|| self.at.saturating_add(usize::from(far)))
    }

    /// A field whose bytes are in the table itself.
    pub fn fixed<const N: usize>(&self, field: usize) -> Result<Option<[u8; N]>> {
        self.field(field).map(|at| fixed(self.all, at)).transpose()
    }

    pub fn u8(&self, field: usize) -> Result<Option<u8>> {
        Ok(self.fixed(field)?.map(u8::from_le_bytes))
    }

    /// A number that is 0 if it is not there.
    pub fn u32(&self, field: usize) -> Result<u32> {
        Ok(self.fixed(field)?.map_or(0, u32::from_le_bytes))
    }

    pub fn u64(&self, field: usize) -> Result<u64> {
        Ok(self.fixed(field)?.map_or(0, u64::from_le_bytes))
    }

    pub fn table(&self, field: usize) -> Result<Option<Table<'a>>> {
        self.field(field).map(|at| Table::at(self.all, follow(self.all, at)?)).transpose()
    }

    /// Where a list begins that has so many bytes for each entry, and how many entries there are.
    fn list(&self, field: usize, size: usize) -> Result<Option<(usize, usize)>> {
        let Some(at) = self.field(field) else { return Ok(None) };
        let at = follow(self.all, at)?;
        let count = u32::from_le_bytes(fixed(self.all, at)?) as usize;
        some(self.all, at + 4, count.checked_mul(size).ok_or_else(cut)?)?;
        Ok(Some((at + 4, count)))
    }

    /// The bytes of a list.
    pub fn bytes(&self, field: usize) -> Result<Option<&'a [u8]>> {
        Ok(self.list(field, 1)?.map(|(at, count)| &self.all[at..][..count]))
    }

    pub fn text(&self, field: usize) -> Result<Option<&'a str>> {
        let text = |bytes| str::from_utf8(bytes).map_err(|_| damaged!("a name is no text"));
        self.bytes(field)?.map(text).transpose()
    }

    /// A list of entries with so many bytes each.
    pub fn entries<const N: usize>(&self, field: usize) -> Result<&'a [[u8; N]]> {
        Ok(self.list(field, N)?.map_or(&[], |(at, count)| self.all[at..][..count * N].as_chunks().0))
    }

    pub fn tables(&self, field: usize) -> Result<Tables<'a>> {
        let (at, count) = self.list(field, 4)?.unwrap_or_default();
        Ok(Tables { all: self.all, at, count })
    }
}

impl<'a> Tables<'a> {
    pub fn get(&self, number: usize) -> Result<Option<Table<'a>>> {
        let table = || Table::at(self.all, follow(self.all, self.at + 4 * number)?);
        (number < self.count).then(table).transpose()
    }

    pub fn iter(self) -> impl Iterator<Item = Result<Table<'a>>> {
        (0..self.count).filter_map(move |number| self.get(number).transpose())
    }

    /// One of them, which stand in the order that `order` tells: how one of them compares with the wanted one.
    pub fn find(&self, order: impl Fn(&Table<'a>) -> Result<Ordering>) -> Result<Option<Table<'a>>> {
        let (mut from, mut to) = (0, self.count);
        while from < to {
            let middle = from + (to - from) / 2;
            let Some(table) = self.get(middle)? else { break };
            match order(&table)? {
                Ordering::Less => from = middle + 1,
                Ordering::Greater => to = middle,
                Ordering::Equal => return Ok(Some(table)),
            }
        }
        Ok(None)
    }
}

/// A value of FlexBuffers, which know no fields: names and types are in the file.
#[derive(Clone, Copy)]
pub struct Flex<'a> {
    all: &'a [u8],
    at: usize,
    /// How many bytes a number has at the place itself, and behind it.
    width: usize,
    child: usize,
    kind: u8,
}

const TEXT: u8 = 5;
const MAP: u8 = 9;

/// A number of 1, 2, 4 or 8 bytes.
fn number(all: &[u8], at: usize, width: usize) -> Result<usize> {
    let mut bytes = [0; 8];
    bytes[..width].copy_from_slice(some(all, at, width)?);
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| cut())
}

impl<'a> Flex<'a> {
    fn new(all: &'a [u8], at: usize, width: usize, kind: u8) -> Flex<'a> {
        Flex { all, at, width, child: 1 << (kind & 3), kind: kind >> 2 }
    }

    pub fn root(all: &'a [u8]) -> Result<Flex<'a>> {
        let [.., kind, width] = *all else { return Err(cut()) };
        let at = (all.len() - 2).checked_sub(usize::from(width));
        match width {
            1 | 2 | 4 | 8 => Ok(Flex::new(all, at.ok_or_else(cut)?, usize::from(width), kind)),
            _ => Err(cut()),
        }
    }

    /// Where a value is that does not fit at its place, and the size that stands in front of it.
    fn behind(&self) -> Result<(usize, usize)> {
        let at = self.at.checked_sub(number(self.all, self.at, self.width)?).ok_or_else(cut)?;
        Ok((at, number(self.all, at.checked_sub(self.child).ok_or_else(cut)?, self.child)?))
    }

    pub fn text(&self) -> Result<Option<&'a str>> {
        if self.kind != TEXT {
            return Ok(None);
        }
        let (at, size) = self.behind()?;
        Ok(str::from_utf8(some(self.all, at, size)?).ok())
    }

    /// The values of a map with their names, or nothing if it is something else.
    pub fn values(&self) -> Result<Vec<(&'a [u8], Flex<'a>)>> {
        if self.kind != MAP {
            return Ok(Vec::new());
        }
        let (at, count) = self.behind()?;
        let kinds = at.checked_add(count.checked_mul(self.child).ok_or_else(cut)?).ok_or_else(cut)?;
        let kinds = some(self.all, kinds, count)?;
        let before = |count: usize| at.checked_sub(count * self.child).ok_or_else(cut);
        let width = number(self.all, before(2)?, self.child)?;
        let names = before(3)?.checked_sub(number(self.all, before(3)?, self.child)?).ok_or_else(cut)?;
        if !matches!(width, 1 | 2 | 4 | 8) {
            return Err(cut());
        }
        let value = |i: usize| {
            let place = names.checked_add(i * width).ok_or_else(cut)?;
            let name = place.checked_sub(number(self.all, place, width)?).ok_or_else(cut)?;
            let name = self.all.get(name..).and_then(|rest| rest.split(|&byte| byte == 0).next()).ok_or_else(cut)?;
            Ok((name, Flex::new(self.all, at + i * self.child, self.child, kinds[i])))
        };
        (0..count).map(value).collect()
    }

    /// A value of a map.
    pub fn get(&self, name: &str) -> Result<Option<Flex<'a>>> {
        Ok(self.values()?.into_iter().find(|(other, _)| *other == name.as_bytes()).map(|(_, value)| value))
    }
}
