//! All that has happened to the values of a chunk before they were written, one step after the other.

use std::mem::swap;

use bolide_base::Result;
use bolide_codecs::{Buffer, Decoder, shuffle, unshuffle};
use bolide_gather::{Block, Encoding, scatter};
use serde_json::Value;

use crate::check::{self, Check};
use crate::chunk::{Chunk, Sharding};
use crate::codec::{Codec, Desk, Layout, PART, Press};
use crate::error::{damaged, unsupported};
use crate::filter::Filter;
use crate::form::Form;
use crate::kind::Kind;
use crate::numbers::Numbers;

#[derive(Clone, Debug)]
pub struct Codecs {
    /// What came before the last codec, if anything did.
    steps: Vec<Step>,
    /// Whether somebody who reads can forget the steps, because they only made the values rounder.
    is_direct: bool,
    /// The last thing that packed the bytes.
    pub codec: Codec,
    /// The checksums behind it, the last one last.
    checks: Vec<Check>,
    /// Whether the bytes of every number have another order than here.
    pub is_swapped: bool,
}

#[derive(Clone, Debug)]
enum Step {
    /// The axes in another order, for values of so many bytes. The first axis was this one before.
    Order(Vec<usize>, usize),
    Filter(Filter),
    /// All first bytes of the numbers, then all second ones, and so on, for numbers of so many bytes.
    Shuffle(usize),
    Packed(Codec),
    Check(Check),
    /// Chunks in a chunk, which somebody has to take apart as a whole.
    Shards(Box<Sharding>),
}

/// Files that are longer than this are not read as a whole when only a part of the chunk is needed.
const LONG: u64 = 1 << 20;
/// It takes longer to start threads than to unpack fewer bytes than this.
const FOR_THREADS: usize = 256 << 10;

/// The steps of a description, and what the values have become after them.
struct Chain {
    steps: Vec<Step>,
    /// How many axes there are.
    axes: usize,
    /// The bytes of a value. Text of any length has no such number.
    size: Option<usize>,
    numbers: Option<Numbers>,
}

impl Chain {
    fn new(axes: usize, form: &Form) -> Chain {
        let numbers = form.dtype().ok().filter(|_| form.inner.is_empty()).map(Numbers::here);
        let numbers = numbers.map(|numbers| Numbers { is_big: numbers.is_big != form.is_swapped, ..numbers });
        Chain { steps: Vec::new(), axes, size: form.size(), numbers }
    }

    fn order(&mut self, order: Vec<usize>) -> Result<()> {
        let size = self.size.ok_or_else(|| unsupported!("text of any length has its axes in another order"))?;
        if !order.is_sorted() {
            self.steps.push(Step::Order(order, size));
        }
        Ok(())
    }

    fn filter(&mut self, filter: Filter) {
        // Bits are in a row, whatever axes there were.
        if filter.stored_bytes(8) == 2 {
            self.axes = 1;
        }
        (self.size, self.numbers) = (Some(filter.stored.size()), Some(filter.stored));
        self.steps.push(Step::Filter(filter));
    }

    /// The same, and give what it makes of a value.
    fn filter_and(&mut self, filter: Filter, value: &[u8]) -> Result<Vec<u8>> {
        let mut after = vec![0; filter.stored_bytes(value.len())];
        filter.encode(value, &mut after)?;
        self.filter(filter);
        Ok(after)
    }

    /// Something of the library numcodecs, which can be a filter or a codec.
    fn numcodecs(&mut self, name: &str, about: &Value, usual_size: usize) -> Result<()> {
        let size = self.size.unwrap_or(1);
        if name == "shuffle" {
            let size = about.get("elementsize").filter(|size| !size.is_null());
            let number = size.map_or(Some(usual_size), |size| usize::try_from(size.as_u64()?).ok());
            let number = number.ok_or_else(|| damaged!("bytes are sorted for numbers of {size:?} bytes"))?;
            self.steps.push(Step::Shuffle(number));
        } else if let Some(check) = Check::named(name, about)? {
            self.steps.push(Step::Check(check));
        } else if let Some(codec) = Codec::named(name, about, size, self.numbers) {
            self.steps.push(Step::Packed(codec));
        } else if Filter::is_known(name) && self.size.is_some() {
            let filter = Filter::numcodecs(name, about, self.numbers)?;
            self.filter(filter);
        } else {
            return Err(unknown(name));
        }
        Ok(())
    }

    /// All of it, with what comes last in places of its own.
    fn done(mut self, is_swapped: bool) -> Codecs {
        let mut checks = Vec::new();
        while let Some(Step::Check(check)) = self.steps.pop_if(|step| matches!(step, Step::Check(_))) {
            checks.push(check);
        }
        checks.reverse();
        let codec = match self.steps.pop_if(|step| matches!(step, Step::Packed(_))) {
            Some(Step::Packed(codec)) => codec,
            _ => Codec::Nothing,
        };
        Codecs { is_direct: self.steps.iter().all(Step::is_done), steps: self.steps, codec, checks, is_swapped }
    }
}

impl Codecs {
    /// Those of version 2, for a chunk with so many axes and values of this kind.
    pub fn version_2(
        filters: &[Value],
        compressor: Option<&Value>,
        axes: usize,
        is_reversed: bool,
        form: &Form,
    ) -> Result<Codecs> {
        let mut chain = Chain::new(axes, form);
        if is_reversed && axes > 1 {
            chain.order((0..axes).rev().collect())?;
        }
        for about in filters.iter().chain(compressor.filter(|about| !about.is_null())) {
            chain.numcodecs(about.get("id").and_then(Value::as_str).unwrap_or_default(), about, 4)?;
        }
        Ok(chain.done(form.is_swapped))
    }

    /// The same of version 3. Where nobody wrote anything, there is the value `fill`.
    pub fn version_3(list: &[Value], axes: usize, form: &Form, fill: &[u8]) -> Result<Codecs> {
        let (mut fill, mut chain, mut is_swapped, mut has_bytes) =
            (fill.to_vec(), Chain::new(axes, form), false, false);
        let nothing = Value::Null;
        for step in list {
            // A step without settings can be just its name.
            let name = step.get("name").unwrap_or(step).as_str().unwrap_or_default();
            let about = step.get("configuration").unwrap_or(&nothing);
            // The library numcodecs has names of its own, some of which are also those of Zarr itself.
            let theirs = name.strip_prefix("numcodecs.").unwrap_or(name);
            let is_filter = matches!(name, "transpose" | "scale_offset" | "cast_value") || Filter::is_known(theirs);
            let codec = Codec::named(theirs, about, 1, None);
            let takes_numbers = matches!(name, "bytes" | "vlen-utf8" | "vlen-bytes" | "sharding_indexed")
                || codec.as_ref().is_some_and(Codec::takes_numbers);
            match has_bytes {
                true if is_filter || takes_numbers => {
                    return Err(damaged!("chunks have become bytes before {name} comes"));
                }
                false if !is_filter && !takes_numbers => {
                    let is_known = codec.is_some() || theirs == "shuffle" || Check::named(theirs, about)?.is_some();
                    let error = || damaged!("nothing says how chunks become bytes before {name} comes");
                    return Err(if is_known { error() } else { unknown(name) });
                }
                _ => {}
            }
            has_bytes |= takes_numbers;
            match name {
                "transpose" => chain.order(order(about.get("order"), chain.axes)?)?,
                "scale_offset" => fill = chain.filter_and(Filter::scale_offset(about, chain.numbers)?, &fill)?,
                "cast_value" => fill = chain.filter_and(Filter::cast_value(about, chain.numbers)?, &fill)?,
                "bytes" if !form.kind.is_any_length() => {
                    let is_big = about.get("endian").and_then(Value::as_str).map(|order| order == "big");
                    if is_big.is_some_and(|is_big| is_big != cfg!(target_endian = "big")) {
                        // It is the last type that has this order.
                        let last = chain.steps.iter_mut().rev().find_map(|step| match step {
                            Step::Filter(filter) => Some(filter),
                            _ => None,
                        });
                        match last {
                            Some(filter) => filter.turn(),
                            None => is_swapped = true,
                        }
                    }
                }
                "vlen-utf8" if form.kind == Kind::Text => {}
                "vlen-bytes" if form.kind == Kind::Blobs => {}
                "sharding_indexed" => {
                    let form = match (chain.numbers, form.kind) {
                        (Some(numbers), Kind::Number(dtype)) if numbers.dtype != dtype => {
                            &Form::from(Kind::Number(numbers.dtype))
                        }
                        _ => form,
                    };
                    chain.steps.push(Step::Shards(Box::new(Sharding::parse(about, chain.axes, form, &fill)?)));
                }
                _ => {
                    let size = chain.size.unwrap_or(1);
                    chain.numcodecs(theirs, about, size)?;
                }
            }
        }
        match has_bytes {
            true => Ok(chain.done(is_swapped)),
            false => Err(damaged!("nothing says how chunks become bytes")),
        }
    }

    /// Whether every chunk has as many bytes as any other of the same shape, and these come without a codec.
    pub fn is_plain(&self) -> bool {
        self.codec == Codec::Nothing && self.steps.is_empty()
    }

    /// Whether to read a chunk as a whole, before anybody looks at how it is stored.
    pub fn wants_whole(&self, chunk: &Chunk) -> bool {
        match self.codec {
            _ if !self.checks.is_empty() || !self.is_direct => true,
            Codec::Nothing => false,
            _ if chunk.bytes().is_some() => true,
            Codec::Blosc(..) => chunk.size() <= LONG,
            _ => true,
        }
    }

    /// The bytes of a chunk that are work for one thread, about, if several can work on the same chunk.
    pub fn part_bytes(&self) -> Option<usize> {
        match self.codec {
            _ if !self.is_direct => None,
            Codec::Nothing if self.checks.is_empty() => Some(PART),
            Codec::Blosc(..) => Some(FOR_THREADS),
            _ => None,
        }
    }

    /// Look how a chunk of `chunk_bytes` is stored. All of its bytes may be here already.
    pub fn layout(&self, chunk: &Chunk, bytes: Option<&[u8]>, chunk_bytes: usize) -> Result<Layout> {
        match self.is_direct {
            true => self.codec.layout(chunk, bytes, chunk_bytes),
            false => Ok(Layout::Whole),
        }
    }

    /// The bytes without their checksums, if these are right.
    pub fn checked<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8]> {
        self.checks.iter().rev().try_fold(bytes, |bytes, check| check.checked(bytes))
    }

    /// Bytes that take so many in a file, if no codec makes them fewer.
    pub fn stored(&self, bytes: usize) -> usize {
        bytes + check::SIZE * self.checks.len()
    }

    /// No file that is right has more bytes for a chunk of so many than this.
    pub fn most_bytes(&self, bytes: usize) -> usize {
        let before = self.steps.iter().fold(bytes, |bytes, step| step.most(bytes));
        self.stored(most_packed(before))
    }

    /// Decode a chunk that has this shape from what [`Codecs::checked`] gives, and say how many bytes its values have.
    pub fn decode(&self, desk: &mut Desk, bytes: &[u8], shape: &[usize], out: &mut [u8]) -> Result<usize> {
        if self.is_direct {
            return self.codec.decode(&mut desk.decoder, bytes, out);
        }
        // The shape and the bytes that a chunk had at most before each step.
        let (mut shape, mut most) = (shape.to_vec(), out.len());
        let mut steps = Vec::with_capacity(self.steps.len());
        for step in self.steps.iter().filter(|step| !step.is_done()) {
            let after = step.shape(&shape);
            steps.push((step, std::mem::replace(&mut shape, after), most));
            most = step.most(most);
        }
        let Desk { decoder, between: [near, far], .. } = desk;
        // How many bytes of `near` are what the chunk is now. At first they may be there already.
        let mut found = match self.codec {
            Codec::Nothing => None,
            _ => Some(self.codec.decode(decoder, bytes, near.sized(most)?)?),
        };
        for (i, (step, shape, most)) in steps.iter().enumerate().rev() {
            let from = found.map_or(bytes, |found| &near.bytes()[..found]);
            if i == 0 {
                return step.decode(decoder, from, shape, out);
            }
            found = Some(step.decode(decoder, from, shape, far.sized(*most)?)?);
            swap(near, far);
        }
        Err(damaged!("a chunk has nothing to decode"))
    }

    /// Whether this version can encode a chunk.
    pub fn check_writable(&self) -> Result<()> {
        let packed = self.steps.iter().filter_map(|step| match step {
            Step::Packed(codec) => Some(codec),
            _ => None,
        });
        if packed.chain([&self.codec]).any(|codec| *codec == Codec::Zfp) {
            return Err(unsupported!("this version does not write zfp"));
        }
        self.steps.iter().try_for_each(|step| match step {
            Step::Shards(shards) => shards.codecs.check_writable(),
            _ => Ok(()),
        })
    }

    /// Encode a chunk that has this shape, and say how many bytes at the front of `out` its file has. If the bytes of
    /// numbers have the other order there, they have it already.
    pub fn encode(&self, press: &mut Press, bytes: &[u8], shape: &[usize], out: &mut Buffer) -> Result<usize> {
        let mut shape = shape.to_vec();
        let [mut near, mut far] = std::mem::take(&mut press.between);
        let mut found = None;
        for step in &self.steps {
            let from = found.map_or(bytes, |found| &near.bytes()[..found]);
            found = Some(step.encode(press, from, &shape, &mut far)?);
            shape = step.shape(&shape);
            swap(&mut near, &mut far);
        }
        let from = found.map_or(bytes, |found| &near.bytes()[..found]);
        let mut size = self.codec.encode(press, from, if self.checks.is_empty() { out } else { &mut far })?;
        for (i, check) in self.checks.iter().enumerate() {
            swap(&mut near, &mut far);
            let from = &near.bytes()[..size];
            size += check::SIZE;
            let to = if i + 1 == self.checks.len() { &mut *out } else { &mut far };
            check.add(from, to.sized(size)?);
        }
        press.between = [near, far];
        Ok(size)
    }
}

impl Step {
    /// Whether what it left is what it got, for anybody who reads.
    fn is_done(&self) -> bool {
        matches!(self, Step::Filter(filter) if filter.is_done())
    }

    /// The most bytes that so many can become.
    fn most(&self, bytes: usize) -> usize {
        match self {
            Step::Order(..) | Step::Shuffle(_) => bytes,
            Step::Filter(filter) => filter.stored_bytes(bytes),
            Step::Packed(_) => most_packed(bytes),
            Step::Check(_) => bytes + check::SIZE,
            Step::Shards(shards) => shards.most_bytes(bytes),
        }
    }

    /// The shape of a chunk after it.
    fn shape(&self, shape: &[usize]) -> Vec<usize> {
        match self {
            Step::Order(order, _) => order.iter().map(|&axis| shape[axis]).collect(),
            _ => shape.to_vec(),
        }
    }

    /// Undo it for a chunk that had this shape before, and say how many bytes come out.
    fn decode(&self, decoder: &mut Decoder, bytes: &[u8], shape: &[usize], out: &mut [u8]) -> Result<usize> {
        match self {
            Step::Order(order, size) => {
                if bytes.len() == out.len() {
                    let steps = steps_of(order, shape);
                    turn(bytes, *size, shape, |axis| steps[axis], out)?;
                }
                Ok(bytes.len())
            }
            Step::Filter(filter) => filter.decode(bytes, out),
            Step::Shuffle(size) => unshuffle(*size, bytes, out),
            Step::Packed(codec) => codec.decode(decoder, bytes, out),
            Step::Check(check) => {
                let bytes = check.checked(bytes)?;
                let room = out.get_mut(..bytes.len());
                room.ok_or_else(|| damaged!("a chunk is longer than it should be"))?.copy_from_slice(bytes);
                Ok(bytes.len())
            }
            Step::Shards(shards) => shards.decode(bytes, shape, out),
        }
    }

    /// Do it for a chunk of this shape, and say how many bytes come out.
    fn encode(&self, press: &mut Press, bytes: &[u8], shape: &[usize], out: &mut Buffer) -> Result<usize> {
        let size = match self {
            Step::Order(order, size) => {
                let shape_after = self.shape(shape);
                let mut steps = vec![1; shape.len()];
                for axis in (1..shape.len()).rev() {
                    steps[axis - 1] = steps[axis] * shape[axis] as u64;
                }
                turn(bytes, *size, &shape_after, |axis| steps[order[axis]], out.sized(bytes.len())?)?;
                bytes.len()
            }
            Step::Filter(filter) => {
                let size = filter.stored_bytes(bytes.len());
                filter.encode(bytes, out.sized(size)?)?;
                size
            }
            Step::Shuffle(size) => {
                shuffle(*size, bytes, out.sized(bytes.len())?);
                bytes.len()
            }
            Step::Packed(codec) => codec.encode(press, bytes, out)?,
            Step::Check(check) => {
                check.add(bytes, out.sized(bytes.len() + check::SIZE)?);
                bytes.len() + check::SIZE
            }
            Step::Shards(shards) => shards.encode(bytes, shape, 1, out)?,
        };
        Ok(size)
    }
}

/// Bytes that do not get shorter are still not much longer after a codec.
fn most_packed(bytes: usize) -> usize {
    bytes.saturating_add(bytes / 8 + (1 << 16))
}

fn unknown(name: &str) -> bolide_base::Error {
    let name = if name.is_empty() { "something without a name" } else { name };
    unsupported!("chunks are written with {name}, which this version does not read")
}

/// The order of so many axes.
fn order(about: Option<&Value>, axes: usize) -> Result<Vec<usize>> {
    let number = |value: &Value| value.as_u64().map(|axis| axis as usize);
    let order: Option<Vec<_>> = about.and_then(Value::as_array).and_then(|order| order.iter().map(number).collect());
    let mut sorted = order.clone().unwrap_or_default();
    sorted.sort_unstable();
    let order = order.filter(|_| sorted.iter().copied().eq(0..axes));
    order.ok_or_else(|| damaged!("the axes of a chunk have the order {about:?}"))
}

/// How far the next value along each axis of a chunk is, when the axes have been put into this order.
fn steps_of(order: &[usize], shape: &[usize]) -> Vec<u64> {
    let (mut steps, mut step) = (vec![0; shape.len()], 1);
    for &axis in order.iter().rev() {
        steps[axis] = step;
        step *= shape[axis] as u64;
    }
    steps
}

/// Copy values of `size` bytes to an array of this shape, where `step` is how far the next one along an axis is in `from`.
fn turn(from: &[u8], size: usize, shape: &[usize], step: impl Fn(usize) -> u64, out: &mut [u8]) -> Result<()> {
    let (mut values, mut to) = (Block::run(0, 0, 0, 1), 1);
    for (axis, &length) in shape.iter().enumerate().rev() {
        values.repeat(length, step(axis), to);
        to *= length;
    }
    scatter(from, 0, &values, Encoding::Plain { size, swapped: None }, out)
}
