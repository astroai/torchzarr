//! What somebody says about a new array.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use super::map_of;
use super::take::{self, Taken};
use crate::{Kind, Value, create};

pub struct New<'py> {
    pub data: Option<Bound<'py, PyAny>>,
    pub shape: Option<Bound<'py, PyAny>>,
    pub dtype: Option<Bound<'py, PyAny>>,
    pub chunks: Option<Bound<'py, PyAny>>,
    pub shards: Option<Bound<'py, PyAny>>,
    pub codecs: Option<Bound<'py, PyAny>>,
    pub fill_value: Option<Bound<'py, PyAny>>,
    pub dimensions: Option<Vec<Option<String>>>,
    pub attributes: Option<Bound<'py, PyDict>>,
}

impl New<'_> {
    /// The description of the array, and its values if there are some.
    pub fn describe(self, order: &str, separator: Option<char>) -> PyResult<(create::New, Option<Taken>)> {
        let is_reversed = match order {
            "C" => false,
            "F" => true,
            _ => return Err(PyValueError::new_err(format!("the order is \"C\" or \"F\", and not {order:?}"))),
        };
        let dtype = self.dtype.as_ref().map(take::form).transpose()?;
        let shape = self.shape.as_ref().map(|shape| numbers(shape, |_| None, 1)).transpose()?;
        let (form, shape) = match (&self.data, dtype, shape) {
            (Some(data), dtype, shape) => {
                let (found, all) = take::form_of(data)?;
                let form = dtype.unwrap_or(found);
                let shape = shape.unwrap_or_else(|| all[..all.len().saturating_sub(form.inner.len())].to_vec());
                (form, shape)
            }
            (None, Some(form), Some(shape)) => (form, shape),
            _ => return Err(PyTypeError::new_err("a new array needs data, or a shape and a dtype")),
        };
        let taken = self.data.as_ref().map(|data| Taken::of(data, &form, &shape)).transpose()?;
        // Nothing, or a negative number, stands for the whole axis.
        let parts = |given: &Option<Bound<'_, PyAny>>| {
            let whole = |axis: usize| shape.get(axis).map(|&length: &usize| length.max(1));
            given.as_ref().map(|given| numbers(given, whole, shape.len())).transpose()
        };
        let (chunks, shards) = (parts(&self.chunks)?, parts(&self.shards)?);
        let about = create::New {
            chunks,
            shards,
            codecs: self.codecs.as_ref().map(codecs).transpose()?,
            fill: self.fill_value.map_or(Ok(Value::Null), |value| take::json(&value, form.kind))?,
            is_reversed,
            separator,
            dimensions: self.dimensions.map(|names| names.into_iter().map(Option::unwrap_or_default).collect()),
            attributes: self.attributes.as_ref().map(map_of).transpose()?.unwrap_or_default(),
            ..create::New::of(form, &shape)
        };
        Ok((about, taken))
    }
}

/// A shape. A single number is for all of so many axes, and `whole` says what nothing or a negative number means.
fn numbers(given: &Bound<'_, PyAny>, whole: impl Fn(usize) -> Option<usize>, axes: usize) -> PyResult<Vec<usize>> {
    let number = |(axis, number): (usize, Option<i64>)| {
        let found = number.and_then(|number| usize::try_from(number).ok()).or_else(|| whole(axis));
        found.ok_or_else(|| PyValueError::new_err(format!("{given} is no shape")))
    };
    let numbers = match given.extract::<i64>() {
        Ok(number) => vec![Some(number); axes],
        Err(_) => given.extract::<Vec<Option<i64>>>()?,
    };
    numbers.into_iter().enumerate().map(number).collect()
}

/// Codecs of any kind as a description has them.
fn codecs(given: &Bound<'_, PyAny>) -> PyResult<Vec<Value>> {
    if given.is_instance_of::<PyList>() || given.is_instance_of::<PyTuple>() {
        return given.try_iter()?.map(|codec| codec_of(&codec?)).collect();
    }
    Ok(vec![codec_of(given)?])
}

fn codec_of(given: &Bound<'_, PyAny>) -> PyResult<Value> {
    if given.is_instance_of::<PyString>() || given.is_instance_of::<PyDict>() {
        return take::json(given, Kind::Text);
    }
    // Those of zarr-python and those of numcodecs.
    for method in ["to_dict", "get_config"] {
        if given.hasattr(method)? {
            return take::json(&given.call_method0(method)?, Kind::Text);
        }
    }
    let text =
        format!("{} is no codec. It is a name, a dict, or one of zarr-python or numcodecs", given.get_type().name()?);
    Err(PyTypeError::new_err(text))
}
