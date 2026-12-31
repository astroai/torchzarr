//! What descriptions hold, as objects of Python.

use bolide_base::DType;
use half::{bf16, f16};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyComplex, PyDict, PyList, PyString};

use crate::loose::{HALF, NUMBER, NUMBERS, half};
use crate::{Array, Form, Kind, Map, Value};

pub fn dictionary<'py>(py: Python<'py>, map: &Map) -> PyResult<Bound<'py, PyDict>> {
    let made = PyDict::new(py);
    for (name, value) in map {
        made.set_item(text(py, name)?, object(py, value)?)?;
    }
    Ok(made)
}

fn object<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        Value::Null => py.None().into_bound(py),
        Value::Bool(value) => value.into_pyobject(py)?.to_owned().into_any(),
        Value::Number(number) => match (number.as_i64(), number.as_u64()) {
            (Some(number), _) => number.into_pyobject(py)?.into_any(),
            (_, Some(number)) => number.into_pyobject(py)?.into_any(),
            _ => number.as_f64().into_pyobject(py)?,
        },
        Value::String(found) => match found.strip_prefix(NUMBER).filter(|name| NUMBERS.contains(name)) {
            Some(name) => name.parse::<f64>().ok().into_pyobject(py)?,
            None => text(py, found)?.into_any(),
        },
        Value::Array(values) => {
            let values: PyResult<Vec<_>> = values.iter().map(|value| object(py, value)).collect();
            PyList::new(py, values?)?.into_any()
        }
        Value::Object(map) => dictionary(py, map)?.into_any(),
    })
}

/// The same text, with halves of letters in it if it had some.
fn text<'py>(py: Python<'py>, found: &str) -> PyResult<Bound<'py, PyString>> {
    if !found.contains(HALF) {
        return Ok(PyString::new(py, found));
    }
    let mut parts = found.split(HALF);
    let mut bytes = parts.next().unwrap_or_default().as_bytes().to_vec();
    for part in parts {
        match half(part) {
            Some(half) => {
                let last = |shift: u32| 0x80 | (half >> shift & 0x3f) as u8;
                bytes.extend([0xe0 | (half >> 12) as u8, last(6), last(0)]);
                bytes.extend(&part.as_bytes()[4..]);
            }
            None => bytes.extend(format!("{HALF}{part}").bytes()),
        }
    }
    PyString::from_encoded_object(&PyBytes::new(py, &bytes), Some(c"utf-8"), Some(c"surrogatepass"))
}

/// The value that chunks have which nobody wrote, exactly as it is in a tensor, or None if the file does not say.
pub fn fill<'py>(py: Python<'py>, array: &Array) -> PyResult<Bound<'py, PyAny>> {
    match array.fill() {
        Some(bytes) => value(py, &array.form, &bytes),
        None => Ok(py.None().into_bound(py)),
    }
}

/// One value with these bytes.
fn value<'py>(py: Python<'py>, form: &Form, bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    if !form.inner.is_empty() {
        // Raw bytes, and fields with several numbers.
        let size = bytes.len() / form.count().max(1);
        let one = Form { inner: Vec::new(), ..form.clone() };
        let values: PyResult<Vec<_>> = bytes.chunks(size.max(1)).map(|bytes| value(py, &one, bytes)).collect();
        return Ok(PyList::new(py, values?)?.into_any());
    }
    let dtype = match form.kind {
        Kind::Number(dtype) => dtype,
        Kind::Blobs => return Ok(PyBytes::new(py, bytes).into_any()),
        Kind::Text => return Ok(String::from_utf8_lossy(bytes).into_pyobject(py)?.into_any()),
        Kind::Letters(_) | Kind::Bytes(_) => return Ok(form.text(bytes).into_pyobject(py)?.into_any()),
        Kind::Record(_) => {
            let made = PyDict::new(py);
            for field in &*form.fields {
                made.set_item(&field.name, value(py, &field.form, &bytes[field.bytes()])?)?;
            }
            return Ok(made.into_any());
        }
    };
    macro_rules! number {
        ($type:ty, $at:expr) => {
            <$type>::from_ne_bytes(
                bytes[$at * size_of::<$type>()..][..size_of::<$type>()].try_into().expect("its size"),
            )
        };
    }
    Ok(match dtype {
        DType::Bool => (bytes[0] != 0).into_pyobject(py)?.to_owned().into_any(),
        DType::Int8 => number!(i8, 0).into_pyobject(py)?.into_any(),
        DType::Int16 => number!(i16, 0).into_pyobject(py)?.into_any(),
        DType::Int32 => number!(i32, 0).into_pyobject(py)?.into_any(),
        DType::Int64 => number!(i64, 0).into_pyobject(py)?.into_any(),
        DType::UInt8 => number!(u8, 0).into_pyobject(py)?.into_any(),
        DType::UInt16 => number!(u16, 0).into_pyobject(py)?.into_any(),
        DType::UInt32 => number!(u32, 0).into_pyobject(py)?.into_any(),
        DType::UInt64 => number!(u64, 0).into_pyobject(py)?.into_any(),
        DType::Float16 => f16::from_bits(number!(u16, 0)).to_f64().into_pyobject(py)?.into_any(),
        DType::BFloat16 => bf16::from_bits(number!(u16, 0)).to_f64().into_pyobject(py)?.into_any(),
        DType::Float32 => f64::from(number!(f32, 0)).into_pyobject(py)?.into_any(),
        DType::Float64 => number!(f64, 0).into_pyobject(py)?.into_any(),
        DType::Complex64 => PyComplex::from_doubles(py, number!(f32, 0).into(), number!(f32, 1).into()).into_any(),
        DType::Complex128 => PyComplex::from_doubles(py, number!(f64, 0), number!(f64, 1)).into_any(),
    })
}
