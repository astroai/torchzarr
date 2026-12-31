//! What an index of Python selects.

use bolide_base::DType;
use bolide_base::python::View;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PyList, PySlice, PyTuple};

use crate::{Along, Span};

/// More rows than this are too many to have a number each.
const MOST_ROWS: usize = 1 << 28;

/// What is wanted of every axis, of which one can have a list.
pub struct Selection {
    /// The places on the axis with the list, if there is one.
    list: Option<(usize, Vec<u64>)>,
    /// For that axis, this is nothing of use.
    spans: Vec<Span>,
    /// The shape of the result. Axes with a single number are gone.
    pub shape: Vec<usize>,
}

/// What one can do with an axis.
#[derive(PartialEq)]
enum Pick {
    Number,
    Slice,
    List,
}

impl Selection {
    /// `key` is what somebody writes in the brackets behind an array of this shape.
    pub fn of(key: &Bound<'_, PyAny>, lens: &[usize]) -> PyResult<Selection> {
        let picks: Vec<_> = match key.cast::<PyTuple>() {
            Ok(items) => items.iter().collect(),
            Err(_) => vec![key.clone()],
        };
        let mut gaps = picks.iter().enumerate().filter(|(_, pick)| pick.is_instance_of::<PyEllipsis>()).map(|(i, _)| i);
        let gap = gaps.next();
        if gaps.next().is_some() {
            return Err(PyIndexError::new_err("an index can have one ellipsis"));
        }
        let count = picks.len() - usize::from(gap.is_some());
        let Some(missing) = lens.len().checked_sub(count) else {
            let text = format!("the index has {count} axes, and the array has {}", lens.len());
            return Err(PyIndexError::new_err(text));
        };
        let gap = gap.unwrap_or(count);
        let mut made = Selection { list: None, spans: Vec::new(), shape: Vec::new() };
        let mut kinds = Vec::new();
        for (axis, &len) in lens.iter().enumerate() {
            let pick = match axis {
                _ if axis < gap => &picks[axis],
                _ if axis < gap + missing => {
                    made.add(Span::first(len));
                    kinds.push(Pick::Slice);
                    continue;
                }
                _ => &picks[axis - missing + 1],
            };
            if let Ok(slice) = pick.cast::<PySlice>() {
                let range = slice.indices(len as isize)?;
                let step = usize::try_from(range.step)
                    .map_err(|_| PyValueError::new_err("slices that go backwards are not supported, as in PyTorch"))?;
                made.add(Span { start: range.start as usize, count: range.slicelength, step });
                kinds.push(Pick::Slice);
            } else if let Some(number) = whole(pick)? {
                made.spans.push(Span { start: inside(number, len, axis)?, count: 1, step: 1 });
                kinds.push(Pick::Number);
            } else {
                if made.list.is_some() {
                    return Err(PyIndexError::new_err("an index can have one list. Use the others on the result"));
                }
                let places = list(pick, len, axis)?;
                made.add(Span { start: 0, count: places.len(), step: 1 });
                made.list = Some((axis, places));
                kinds.push(Pick::List);
            }
        }
        // PyTorch and NumPy count numbers as lists here, and move the axis of the list to the front if a slice is
        // between them. Nobody expects that, so there is no such index.
        let is_picked = |kind: &Pick| *kind != Pick::Slice;
        let first = kinds.iter().position(is_picked).unwrap_or(0);
        let last = kinds.iter().rposition(is_picked).unwrap_or(0);
        let is_apart = kinds.get(first..=last).is_some_and(|kinds| kinds.contains(&Pick::Slice));
        if made.list.is_some() && is_apart && kinds[0] != Pick::List {
            return Err(PyIndexError::new_err(
                "an index with a list cannot have a slice between the list and a number, unless the list comes first. \
                 Take the number on the result",
            ));
        }
        Ok(made)
    }

    fn add(&mut self, span: Span) {
        self.spans.push(span);
        self.shape.push(span.count);
    }

    /// What [`crate::Array::read_rows`] needs: the number of the first axes, and the rows. Those are for all axes up to the
    /// one with the list. The spans of the others follow.
    pub fn rows(&self, lens: &[usize]) -> PyResult<(usize, Vec<u64>, &[Span])> {
        let axes = self.list.as_ref().map_or(lens.len().min(1), |(axis, _)| axis + 1);
        let count = (0..axes).try_fold(1, |all: usize, axis| all.checked_mul(self.spans[axis].count));
        if count.is_none_or(|count| count > MOST_ROWS) {
            return Err(PyIndexError::new_err("a list behind such long axes is too much for one read"));
        }
        let mut rows = vec![0];
        for (axis, &len) in lens.iter().enumerate().take(axes) {
            let places = self.places(axis);
            rows = rows.iter().flat_map(|row| places.iter().map(move |place| row * len as u64 + place)).collect();
        }
        Ok((axes, rows, &self.spans[axes..]))
    }

    /// The same for a write.
    pub fn along(&self) -> Vec<Along> {
        let axes = self.spans.iter().enumerate();
        let along = |(axis, &span)| match &self.list {
            Some((listed, places)) if *listed == axis => Along::List(places.clone()),
            _ => Along::Span(span),
        };
        axes.map(along).collect()
    }

    /// All places on an axis.
    fn places(&self, axis: usize) -> Vec<u64> {
        match &self.list {
            Some((listed, places)) if *listed == axis => places.clone(),
            _ => {
                let Span { start, count, step } = self.spans[axis];
                (0..count).map(|i| (start + i * step) as u64).collect()
            }
        }
    }

    /// The same with a row for every value.
    pub fn values(&self, lens: &[usize]) -> PyResult<Vec<u64>> {
        if self.shape.iter().try_fold(1, |all: usize, &count| all.checked_mul(count)).is_none_or(|all| all > MOST_ROWS)
        {
            return Err(PyIndexError::new_err("this is too much text for one read"));
        }
        let mut values = vec![0];
        for (axis, &len) in lens.iter().enumerate() {
            let places = self.places(axis);
            values = values.iter().flat_map(|row| places.iter().map(move |place| row * len as u64 + place)).collect();
        }
        Ok(values)
    }
}

/// Boxes of the same shape.
pub struct Boxes {
    pub starts: Vec<Vec<usize>>,
    pub size: Vec<usize>,
    /// Of the result.
    pub shape: Vec<usize>,
}

impl Boxes {
    /// Boxes that begin at these places, each with as many places on the last of its axes as `size` says.
    pub fn of(starts: &Bound<'_, PyAny>, size: &[usize], lens: &[usize]) -> PyResult<Boxes> {
        // Without a row, only a tensor can still say how many axes they have.
        let shape = starts.getattr_opt("shape")?.and_then(|shape| shape.extract::<Vec<usize>>().ok());
        let columns = shape.and_then(|shape| shape.get(1).copied()).unwrap_or(size.len());
        let starts = plain(starts)?;
        let rows: Vec<Vec<i64>> = match starts.extract::<Vec<i64>>() {
            // A plain list has the starts on one axis.
            Ok(numbers) if !numbers.is_empty() => numbers.into_iter().map(|number| vec![number]).collect(),
            _ => starts.extract()?,
        };
        let axes = rows.first().map_or(columns, Vec::len);
        if rows.iter().any(|row| row.len() != axes) {
            return Err(PyValueError::new_err("all rows of starts have the same length"));
        }
        if axes == 0 || axes > lens.len() || size.len() > axes {
            return Err(PyValueError::new_err(format!(
                "a start on {axes} axes and a size of {} do not fit an array with {} axes",
                size.len(),
                lens.len()
            )));
        }
        let single = axes - size.len();
        let counts: Vec<_> = (0..lens.len())
            .map(|axis| match axis {
                _ if axis < single => 1,
                _ if axis < axes => size[axis - single],
                _ => lens[axis],
            })
            .collect();
        let start_of = |row: &Vec<i64>| {
            let places = lens.iter().enumerate().map(|(axis, &len)| match row.get(axis) {
                None => Ok(0),
                Some(&start) if axis < single => inside(start, len, axis),
                Some(&start) => {
                    let place = usize::try_from(start).ok();
                    let place = place.filter(|place| place.checked_add(counts[axis]).is_some_and(|end| end <= len));
                    place.ok_or_else(|| {
                        let text = format!(
                            "a box from {start} on with the length {} leaves axis {axis}, which has the length {len}",
                            counts[axis]
                        );
                        PyIndexError::new_err(text)
                    })
                }
            });
            places.collect::<PyResult<Vec<_>>>()
        };
        let shape = [&[rows.len()], &counts[single..]].concat();
        Ok(Boxes { starts: rows.iter().map(start_of).collect::<PyResult<_>>()?, size: counts, shape })
    }
}

/// Tensors and arrays of any library as lists.
fn plain<'py>(object: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if object.is_instance_of::<PyList>() || !object.hasattr("tolist")? {
        return Ok(object.clone());
    }
    object.call_method0("tolist")
}

/// A whole number, or None if it is something with several of them.
fn whole(pick: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    if pick.is_exact_instance_of::<PyInt>() {
        return Ok(Some(pick.extract().map_err(|_| PyIndexError::new_err("a number of the index is too large"))?));
    }
    if pick.is_none() || pick.is_instance_of::<PyBool>() {
        return Err(wrong());
    }
    if pick.is_instance_of::<PyList>() {
        return Ok(None);
    }
    match pick.getattr_opt("ndim")?.map(|axes| axes.extract::<usize>()).transpose()? {
        Some(1..) => Ok(None),
        // A tensor with a single boolean would count as 0 or 1.
        Some(0) if View::of(pick).is_ok_and(|view| view.dtype() == DType::Bool) => Err(wrong()),
        _ => Ok(pick.extract().ok()),
    }
}

fn wrong() -> PyErr {
    PyTypeError::new_err("an index has numbers, slices, and lists or tensors of numbers")
}

/// Counts from the end if it is negative.
fn inside(number: i64, len: usize, axis: usize) -> PyResult<usize> {
    let place = if number < 0 { len.checked_add_signed(number as isize) } else { usize::try_from(number).ok() };
    place
        .filter(|&place| place < len)
        .ok_or_else(|| PyIndexError::new_err(format!("{number} is not on axis {axis}, which has the length {len}")))
}

/// The places in a list or a tensor, or those where a mask is true.
fn list(pick: &Bound<'_, PyAny>, len: usize, axis: usize) -> PyResult<Vec<u64>> {
    let items = plain(pick)?;
    let items: Vec<Bound<'_, PyAny>> = items.try_iter().map_err(|_| wrong())?.collect::<PyResult<_>>()?;
    if items.first().is_some_and(|item| item.is_instance_of::<PyBool>()) {
        let mask: Vec<bool> = items.iter().map(|item| item.extract()).collect::<PyResult<_>>()?;
        if mask.len() != len {
            let text = format!("the mask for axis {axis} has {} entries, and the axis has {len}", mask.len());
            return Err(PyIndexError::new_err(text));
        }
        return Ok((0..).zip(mask).filter(|(_, is_wanted)| *is_wanted).map(|(i, _)| i).collect());
    }
    items.iter().map(|item| Ok(inside(whole(item)?.ok_or_else(wrong)?, len, axis)? as u64)).collect()
}
