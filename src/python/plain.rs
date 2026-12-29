//! What descriptions hold, as objects of Python.

use bolide_base::DType;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyList};

use crate::{Array, Kind, Map, Value};

pub fn dictionary<'py>(py: Python<'py>, map: &Map) -> PyResult<Bound<'py, PyDict>> {
    let made = PyDict::new(py);
    for (name, value) in map {
        made.set_item(name, object(py, value)?)?;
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
        Value::String(text) => text.into_pyobject(py)?.into_any(),
        Value::Array(values) => {
            let values: PyResult<Vec<_>> = values.iter().map(|value| object(py, value)).collect();
            PyList::new(py, values?)?.into_any()
        }
        Value::Object(map) => dictionary(py, map)?.into_any(),
    })
}

/// The number that chunks have which nobody wrote, exactly as it is in a tensor, or None if the file does not say.
pub fn fill<'py>(py: Python<'py>, array: &Array) -> PyResult<Bound<'py, PyAny>> {
    let Some(bytes) = array.fill() else { return Ok(py.None().into_bound(py)) };
    let Kind::Number(dtype) = array.kind else {
        let text = match array.kind {
            Kind::Letters(_) => {
                let letters = bytes.as_chunks().0.iter().map(|&letter| u32::from_ne_bytes(letter));
                letters.take_while(|&letter| letter != 0).filter_map(char::from_u32).collect()
            }
            _ => String::from_utf8_lossy(&bytes).trim_end_matches('\0').to_owned(),
        };
        return Ok(text.into_pyobject(py)?.into_any());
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
        DType::Float16 => crate::kind::from_half(number!(u16, 0)).into_pyobject(py)?.into_any(),
        DType::Float32 => f64::from(number!(f32, 0)).into_pyobject(py)?.into_any(),
        DType::Float64 => number!(f64, 0).into_pyobject(py)?.into_any(),
        DType::Complex64 => PyComplex::from_doubles(py, number!(f32, 0).into(), number!(f32, 1).into()).into_any(),
        DType::Complex128 => PyComplex::from_doubles(py, number!(f64, 0), number!(f64, 1)).into_any(),
        DType::BFloat16 => py.None().into_bound(py),
    })
}
