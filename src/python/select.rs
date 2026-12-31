//! What an index of Python selects.

use bolide_base::python::index::{self, Pick};
use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;

use crate::{Along, Array, Span};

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

impl Selection {
    /// `key` is what somebody writes in the brackets behind an array of this shape.
    pub fn of(key: &Bound<'_, PyAny>, lens: &[usize]) -> PyResult<Selection> {
        let picks = index::picks(key, &long(lens))?;
        // PyTorch and NumPy count numbers as lists here, and move the axis of the list to the front if a slice is
        // between them. Nobody expects that, so there is no such index.
        let is_picked = |pick: &Pick| !matches!(pick, Pick::Span(_));
        let first = picks.iter().position(is_picked).unwrap_or(0);
        let last = picks.iter().rposition(is_picked).unwrap_or(0);
        let is_apart = picks.get(first..=last).is_some_and(|picks| !picks.iter().all(is_picked));
        let starts_with_list = matches!(picks.first(), Some(Pick::List(_)));
        let mut made = Selection { list: None, spans: Vec::new(), shape: Vec::new() };
        for (axis, pick) in picks.into_iter().enumerate() {
            match pick {
                Pick::Number(place) => made.spans.push(Span { start: place as usize, count: 1, step: 1 }),
                Pick::Span(span) => {
                    made.add(Span { start: span.start as usize, count: span.count, step: span.step as usize })
                }
                Pick::List(_) if made.list.is_some() => {
                    return Err(PyIndexError::new_err("an index can have one list. Use the others on the result"));
                }
                Pick::List(places) => {
                    made.add(Span::first(places.len()));
                    made.list = Some((axis, places));
                }
            }
        }
        if made.list.is_some() && is_apart && !starts_with_list {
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
    pub fn rows(&self, array: &Array) -> PyResult<(usize, Vec<u64>, &[Span])> {
        if self.list.is_none() && !array.has_long_rows(&self.spans) {
            return Ok((0, vec![0], &self.spans));
        }
        let lens = &array.shape;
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
        let index::Selection { boxes, shape } = index::Selection::crops(starts, size, &long(lens))?;
        // On the axes that the result does not have, each box has a single place.
        let single = lens.len() + 1 - shape.len();
        let starts = boxes.iter().map(|spans| spans.iter().map(|span| span.start as usize).collect());
        Ok(Boxes { starts: starts.collect(), size: [&vec![1; single], &shape[1..]].concat(), shape })
    }
}

fn long(lens: &[usize]) -> Vec<u64> {
    lens.iter().map(|&len| len as u64).collect()
}
