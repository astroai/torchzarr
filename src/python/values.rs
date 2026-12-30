//! What a read gives: a tensor, lists of text, or a dict with one of these for every field of the records.

use bolide_base::{Array as Memory, DType, Result};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

use super::Goal;
use crate::error::argument;
use crate::{Form, Kind};

/// The values, and their shape if they are no tensor.
pub enum Values {
    Numbers(Memory),
    Texts(Vec<String>, Vec<usize>),
    Blobs(Vec<Vec<u8>>, Vec<usize>),
    Fields(Vec<(String, Values)>),
}

impl Values {
    /// Get new memory for values of this shape, let `read` fill it, and make of it what it is.
    pub fn read(
        form: &Form,
        shape: &[usize],
        threads: usize,
        read: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Values> {
        if let Kind::Number(dtype) = form.kind {
            let mut memory = Memory::new(dtype, &[shape, &form.inner].concat())?;
            read(memory.bytes_mut())?;
            return Ok(Values::Numbers(memory));
        }
        let size = form.size().ok_or_else(|| argument!("values of any length have no memory that one could fill"))?;
        let mut records = Memory::new(DType::UInt8, &[shape, &[size]].concat())?;
        read(records.bytes_mut())?;
        Values::split(form, records.bytes(), (size, 0), shape, threads)
    }

    /// The part of these records that starts at a byte of each. `size` is that of a whole one.
    fn split(
        form: &Form,
        records: &[u8],
        (size, start): (usize, usize),
        shape: &[usize],
        threads: usize,
    ) -> Result<Values> {
        let whole = [shape, &form.inner].concat();
        if let Kind::Number(dtype) = form.kind {
            let mut memory = Memory::new(dtype, &whole)?;
            form.column(records, size, start, memory.bytes_mut(), threads)?;
            return Ok(Values::Numbers(memory));
        }
        let is_record = matches!(form.kind, Kind::Record(_));
        if is_record && form.inner.is_empty() {
            let fields = form.fields.iter().map(|field| {
                let part = Values::split(&field.form, records, (size, start + field.start), shape, threads)?;
                Ok((field.name.clone(), part))
            });
            return Ok(Values::Fields(fields.collect::<Result<_>>()?));
        }
        let bytes = form.size().unwrap_or(0);
        let mut column = Memory::new(DType::UInt8, &[shape, &[bytes]].concat())?;
        form.column(records, size, start, column.bytes_mut(), threads)?;
        if is_record {
            // Every record has several smaller ones.
            let one = Form { inner: Vec::new(), ..form.clone() };
            let size = one.size().unwrap_or(0);
            return Values::split(&one, column.bytes(), (size, 0), &whole, threads);
        }
        Ok(Values::Texts(form.texts(column.bytes()), whole))
    }

    pub fn give<'py>(self, py: Python<'py>, goal: &Goal) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Values::Numbers(memory) => goal.give(py, memory),
            Values::Texts(texts, shape) => nested(py, texts, &shape),
            Values::Blobs(blobs, shape) => {
                nested(py, blobs.iter().map(|bytes| PyBytes::new(py, bytes)).collect(), &shape)
            }
            Values::Fields(fields) => {
                let made = PyDict::new(py);
                for (name, values) in fields {
                    made.set_item(name, values.give(py, goal)?)?;
                }
                Ok(made.into_any())
            }
        }
    }
}

/// Lists in lists, from values one after the other.
fn nested<'py, T: IntoPyObject<'py>>(py: Python<'py>, values: Vec<T>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let mut values = PyList::new(py, values)?;
    let Some((_, inner)) = shape.split_first() else { return values.get_item(0) };
    for (axis, &n) in inner.iter().enumerate().rev() {
        let count = shape[..=axis].iter().product::<usize>();
        let parts = (0..count).map(|i| values.get_slice(i * n, (i + 1) * n));
        values = PyList::new(py, parts.collect::<Vec<_>>())?;
    }
    Ok(values.into_any())
}
