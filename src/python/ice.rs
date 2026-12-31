//! What Python says about a store of Icechunk: which version somebody wants, and who has the chunks that are elsewhere.

use std::path::PathBuf;

use bolide_far::python::Given;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyDict, PyString};

use super::{function, given};
use crate::{At, Dates, Elsewhere, Place};

/// The version that somebody wants, if they say anything about it.
pub fn at(branch: Option<String>, tag: Option<String>, snapshot: Option<String>) -> PyResult<Option<At>> {
    let all = [branch.map(At::Branch), tag.map(At::Tag), snapshot.map(At::Snapshot)];
    let mut all = all.into_iter().flatten();
    let at = all.next();
    match all.next() {
        Some(_) => Err(PyValueError::new_err("one of branch, tag and snapshot is enough")),
        None => Ok(at),
    }
}

/// The places of chunks that are not in the store: what their addresses begin with, or a list of that, or a dict. A dict
/// can also have options of fsspec for these files, or say who has copies of them, with anything else that `open` takes.
pub fn elsewhere(places: &Bound<'_, PyAny>) -> PyResult<Vec<Elsewhere>> {
    if let Ok(places) = places.cast::<PyDict>() {
        return places.iter().map(|(prefix, source)| place(&prefix, Some(source))).collect();
    }
    if places.is_instance_of::<PyString>() || places.hasattr("__fspath__")? {
        return Ok(vec![place(places, None)?]);
    }
    places.try_iter()?.map(|prefix| place(&prefix?, None)).collect()
}

fn place(address: &Bound<'_, PyAny>, source: Option<Bound<'_, PyAny>>) -> PyResult<Elsewhere> {
    let py = address.py();
    let text = address.str()?.to_string();
    // A path stands for the address that Icechunk has for it.
    let (prefix, path) = if !text.contains("://") {
        let path = py.import("pathlib")?.getattr("Path")?.call1((address,))?.call_method0("absolute")?;
        (path.call_method0("as_uri")?.extract()?, Some(path.extract::<PathBuf>()?))
    } else if text.starts_with("file://") {
        let path = py.import("urllib.parse")?.call_method1("urlsplit", (&text,))?.getattr("path")?;
        (text, Some(py.import("urllib.request")?.call_method1("url2pathname", (path,))?.extract()?))
    } else {
        (text, None)
    };
    let is_true = |source: &Bound<'_, PyAny>| source.cast::<PyBool>().is_ok_and(|is| is.is_true());
    let options = match source.filter(|source| !source.is_none() && !is_true(source)) {
        None => PyDict::new(py),
        Some(source) => match source.cast_into::<PyDict>() {
            Ok(options) => options,
            Err(source) => {
                let place = files(&given(source.into_inner().as_any())?, &prefix)?;
                return Ok(Elsewhere { prefix, place, dates: Dates::Unknown });
            }
        },
    };
    if let Some(path) = path {
        return Ok(Elsewhere { prefix, place: Place::Path(path), dates: Dates::System });
    }
    static ORIGINALS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    let originals = function(py, &ORIGINALS, ("originals", include_str!("originals.py")), "originals")?;
    let (there, dates): (Bound<'_, PyAny>, Bound<'_, PyAny>) = originals.call1((&prefix, options))?.extract()?;
    let place = files(&Given::of(&there)?, &prefix)?;
    let dates = match Given::of(&dates)? {
        Given::Store(dates, _) => Dates::Store(dates),
        _ => Dates::Unknown,
    };
    Ok(Elsewhere { prefix, place, dates })
}

fn files(given: &Given, prefix: &str) -> PyResult<Place> {
    match given {
        Given::Path(path) => Ok(Place::Path(path.clone())),
        Given::Store(store, _) => Ok(Place::Store(store.clone())),
        Given::Bytes(_) => Err(PyTypeError::new_err(format!("{prefix} stands for files, and not for bytes"))),
    }
}
