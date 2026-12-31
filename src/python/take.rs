//! Values that somebody gives to write them, and the types that they say.

use bolide_base::python::View;
use bolide_base::{Array as Memory, DType};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::error::argument;
use crate::kind::text_of;
use crate::{Field, Form, Kind, Map, Value};

/// Values in the order of the array, for [`crate::Array::write`] and [`crate::Array::write_any_length`].
pub enum Taken {
    /// The memory of a tensor, which nobody has to copy.
    There(View),
    Copied(Memory),
    AnyLength(Vec<Vec<u8>>),
}

impl Taken {
    /// Take values of this form and shape. A single one is for all places.
    pub fn of(given: &Bound<'_, PyAny>, form: &Form, shape: &[usize]) -> PyResult<Taken> {
        let whole = [shape, &form.inner].concat();
        let count = shape.iter().product::<usize>();
        if form.kind.is_any_length() {
            let mut values = Vec::new();
            let found = flatten(&listed(given)?, &mut |value| {
                values.push(any_length(value, form.kind)?);
                Ok(())
            })?;
            if found.is_empty() && !shape.is_empty() {
                values = vec![values.swap_remove(0); count];
            } else {
                check_shape(&found, &whole)?;
            }
            return Ok(Taken::AnyLength(values));
        }
        if let Kind::Record(size) = form.kind {
            return Taken::records(given, form, size, &whole);
        }
        if let Some(view) = view(given, form)? {
            if view.shape() != whole {
                if view.shape().is_empty() || view.shape() == form.inner {
                    let mut one = vec![0; form.size().unwrap_or(0)];
                    view.copy_to(&mut one);
                    if view.is_swapped() {
                        crate::numbers::swap(&mut one, view.dtype().unit());
                    }
                    let one = if view.shape() == form.inner { one } else { one[..form.dtype()?.size()].to_vec() };
                    return Taken::repeated(form, &whole, &one);
                }
                check_shape(view.shape(), &whole)?;
            }
            if view.is_contiguous() && !view.is_swapped() {
                return Ok(Taken::There(view));
            }
            let mut memory = Memory::new(view.dtype(), &whole)?;
            view.copy_to(memory.bytes_mut());
            if view.is_swapped() {
                crate::numbers::swap(memory.bytes_mut(), view.dtype().unit());
            }
            return Ok(Taken::Copied(memory));
        }
        // Numbers or text in lists.
        let (mut bytes, one) = (Vec::new(), Form { inner: Vec::new(), ..form.clone() });
        let found = flatten(&listed(given)?, &mut |value| {
            bytes.extend(one.fill(&json(value, form.kind)?)?);
            Ok(())
        })?;
        if found.is_empty() || found == form.inner {
            return Taken::repeated(form, &whole, &bytes);
        }
        check_shape(&found, &whole)?;
        let mut memory = Memory::new(DType::UInt8, &[bytes.len()])?;
        memory.bytes_mut().copy_from_slice(&bytes);
        Ok(Taken::Copied(memory))
    }

    fn repeated(form: &Form, whole: &[usize], value: &[u8]) -> PyResult<Taken> {
        let size = form.kind.size().unwrap_or(1);
        let mut memory = Memory::new(DType::UInt8, &[whole, &[size]].concat())?;
        memory.bytes_mut().chunks_exact_mut(value.len()).for_each(|out| out.copy_from_slice(value));
        Ok(Taken::Copied(memory))
    }

    /// Records come as a dict with something for every field, or as an array of NumPy that has them.
    fn records(given: &Bound<'_, PyAny>, form: &Form, size: usize, whole: &[usize]) -> PyResult<Taken> {
        let names = match given.cast::<PyDict>() {
            Ok(dict) => dict.keys().extract::<Vec<String>>()?,
            Err(_) => fields_of(given)?.ok_or_else(|| {
                PyTypeError::new_err("records come as a dict with a tensor for each field, or as an array of NumPy")
            })?,
        };
        if let Some(name) = names.iter().find(|name| !form.fields.iter().any(|field| field.name == **name)) {
            return Err(PyKeyError::new_err(format!("the records have no field with the name {name}")));
        }
        let mut memory = Memory::new(DType::UInt8, &[whole, &[size]].concat())?;
        for field in &*form.fields {
            if !names.contains(&field.name) {
                return Err(PyKeyError::new_err(format!("there is nothing for the field {}", field.name)));
            }
            let taken = Taken::of(&given.get_item(&field.name)?, &field.form, whole)?;
            let bytes = taken.bytes()?;
            let width = field.form.size().unwrap_or(0).max(1);
            for (record, value) in memory.bytes_mut().chunks_exact_mut(size).zip(bytes.chunks_exact(width)) {
                record[field.bytes()].copy_from_slice(value);
            }
        }
        Ok(Taken::Copied(memory))
    }

    pub fn bytes(&self) -> bolide_base::Result<&[u8]> {
        match self {
            Taken::There(view) => view.bytes(),
            Taken::Copied(memory) => Ok(memory.bytes()),
            Taken::AnyLength(_) => Err(argument!("these are values of any length")),
        }
    }
}

/// The names of the fields of an array of NumPy.
fn fields_of(given: &Bound<'_, PyAny>) -> PyResult<Option<Vec<String>>> {
    let names = given.getattr_opt("dtype")?.map(|dtype| dtype.getattr_opt("names")).transpose()?.flatten();
    names.filter(|names| !names.is_none()).map(|names| names.extract()).transpose()
}

/// The memory of a tensor, which has to have the numbers of this form. There is none of lists and single numbers.
fn view(given: &Bound<'_, PyAny>, form: &Form) -> PyResult<Option<View>> {
    let is_plain = given.is_instance_of::<PyList>()
        || given.is_instance_of::<PyTuple>()
        || given.is_instance_of::<PyString>()
        || given.is_instance_of::<PyBytes>();
    if is_plain || !given.hasattr("shape")? || matches!(form.kind, Kind::Letters(_) | Kind::Bytes(_)) {
        return Ok(None);
    }
    let (given, time) = here(given)?;
    let view = View::of(&given)?;
    let (found, wanted) = (time.as_deref().unwrap_or(view.dtype().name()), form.dtype()?.name());
    let is_right = match (&time, &form.time) {
        (Some(time), Some(wanted)) => time == wanted,
        _ => view.dtype().name() == wanted,
    };
    match is_right {
        true => Ok(Some(view)),
        false => {
            let wanted = form.time.as_deref().unwrap_or(wanted);
            Err(PyTypeError::new_err(format!("the array has {wanted}, and the values are {found}. Convert them first")))
        }
    }
}

/// The same tensor in the memory of the CPU, without its history. NumPy lets nobody see its times, which are whole numbers
/// that stand for this type.
fn here<'py>(given: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, Option<String>)> {
    if given.hasattr("detach")? {
        return Ok((given.call_method0("detach")?.call_method0("cpu")?, None));
    }
    let py = given.py();
    let dtype = given.getattr_opt("dtype")?;
    let kind = dtype.as_ref().map(|dtype| dtype.getattr_opt("kind")).transpose()?.flatten();
    let kind: Option<String> = kind.and_then(|kind| kind.extract().ok());
    if let (Some(dtype), Some("M" | "m")) = (&dtype, kind.as_deref()) {
        let whole = py.import("numpy")?.call_method1("asarray", (given,))?;
        let order: String = dtype.getattr("byteorder")?.extract()?;
        let whole = whole.call_method1("view", (format!("{order}i8"),))?;
        return Ok((whole, Some(dtype.getattr("name")?.extract()?)));
    }
    // Raw bytes, for which NumPy has a type without any numbers.
    if let (Some(dtype), Some("V")) = (&dtype, kind.as_deref()) {
        let size: usize = dtype.getattr("itemsize")?.extract()?;
        let bytes = py.import("numpy")?.call_method1("ascontiguousarray", (given,))?;
        let shape: Vec<usize> = given.getattr("shape")?.extract()?;
        let bytes = bytes.call_method1("view", ("u1",))?;
        return Ok((bytes.call_method1("reshape", ([&*shape, &[size]].concat(),))?, None));
    }
    // An array of JAX can be on several devices.
    if given.hasattr("addressable_shards")? {
        return Ok((py.import("jax")?.call_method1("device_get", (given,))?, None));
    }
    Ok((given.clone(), None))
}

/// Arrays of text and single numbers of NumPy as something of Python itself.
fn listed<'py>(given: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if given.is_instance_of::<PyList>() || !given.hasattr("tolist")? {
        return Ok(given.clone());
    }
    given.call_method0("tolist")
}

/// Give everything in lists in lists to `take`, and say what shape they have.
fn flatten(given: &Bound<'_, PyAny>, take: &mut impl FnMut(&Bound<'_, PyAny>) -> PyResult<()>) -> PyResult<Vec<usize>> {
    if !given.is_instance_of::<PyList>() && !given.is_instance_of::<PyTuple>() {
        take(given)?;
        return Ok(Vec::new());
    }
    let (mut count, mut shape) = (0, None);
    for item in given.try_iter()? {
        let found = flatten(&item?, take)?;
        if shape.replace(found.clone()).is_some_and(|before| before != found) {
            return Err(PyValueError::new_err("the lists in a list have different lengths"));
        }
        count += 1;
    }
    Ok([&[count], &*shape.unwrap_or_default()].concat())
}

fn check_shape(found: &[usize], wanted: &[usize]) -> PyResult<()> {
    match found == wanted {
        true => Ok(()),
        false => {
            let text = format!("the values have the shape {found:?}, and the places for them have {wanted:?}");
            Err(PyValueError::new_err(text))
        }
    }
}

fn any_length(given: &Bound<'_, PyAny>, kind: Kind) -> PyResult<Vec<u8>> {
    match (kind, given.cast::<PyString>(), given.cast::<PyBytes>()) {
        (Kind::Text, Ok(text), _) => Ok(text.to_str()?.as_bytes().to_vec()),
        (Kind::Blobs, _, Ok(bytes)) => Ok(bytes.as_bytes().to_vec()),
        (kind, ..) => {
            let wanted = if kind == Kind::Text { "text" } else { "bytes" };
            Err(PyTypeError::new_err(format!("the array has {wanted}, and this is {}", given.get_type().name()?)))
        }
    }
}

/// A single value as a description has it.
pub fn json(given: &Bound<'_, PyAny>, kind: Kind) -> PyResult<Value> {
    let number = |number: f64| match number {
        _ if number.is_nan() => "NaN".into(),
        f64::INFINITY => "Infinity".into(),
        f64::NEG_INFINITY => "-Infinity".into(),
        number => Value::from(number),
    };
    let given = if given.hasattr("shape")? { &listed(given)? } else { given };
    Ok(if given.is_none() {
        Value::Null
    } else if let Ok(truth) = given.cast::<PyBool>() {
        truth.is_true().into()
    } else if given.is_instance_of::<PyInt>() {
        match (given.extract::<i64>(), given.extract::<u64>()) {
            (Ok(whole), _) => whole.into(),
            (_, Ok(whole)) => whole.into(),
            // Only floats have room for it.
            _ => number(given.extract()?),
        }
    } else if given.is_instance_of::<PyFloat>() {
        number(given.extract()?)
    } else if let Ok(text) = given.cast::<PyString>() {
        match (text.to_str()?, kind) {
            (text, Kind::Bytes(_) | Kind::Blobs) => text_of(text.as_bytes()).into(),
            (text, _) => text.into(),
        }
    } else if let Ok(bytes) = given.cast::<PyBytes>() {
        text_of(bytes.as_bytes()).into()
    } else if let Ok(dict) = given.cast::<PyDict>() {
        let mut map = Map::new();
        for (name, value) in dict {
            map.insert(name.extract()?, json(&value, kind)?);
        }
        map.into()
    } else if let Ok(list) = given.cast::<PyList>() {
        list.iter().map(|value| json(&value, kind)).collect::<PyResult<Vec<_>>>()?.into()
    } else if let Ok(list) = given.cast::<PyTuple>() {
        list.iter().map(|value| json(&value, kind)).collect::<PyResult<Vec<_>>>()?.into()
    } else if given.hasattr("imag")? {
        // Whatever has a number behind the point in the description of a complex one is one of these.
        vec![number(given.getattr("real")?.extract()?), number(given.getattr("imag")?.extract()?)].into()
    } else {
        return Err(PyTypeError::new_err(format!("{} cannot be in a description", given.get_type().name()?)));
    })
}

/// What somebody means by a type: a name such as "float32", "<f4", "datetime64[ns]", "str" or "bytes", a type of any
/// library, or a dict or a list with those of the fields of records.
pub fn form(given: &Bound<'_, PyAny>) -> PyResult<Form> {
    if let Ok(dict) = given.cast::<PyDict>() {
        let fields = dict.iter().map(|(name, dtype)| Ok((name.extract()?, form(&dtype)?, Vec::new())));
        return record(fields.collect::<PyResult<_>>()?);
    }
    if let Ok(list) = given.cast::<PyList>() {
        let fields = list.iter().map(|field| {
            let shape = if field.len()? > 2 { field.get_item(2)?.extract()? } else { Vec::new() };
            Ok((field.get_item(0)?.extract()?, form(&field.get_item(1)?)?, shape))
        });
        return record(fields.collect::<PyResult<_>>()?);
    }
    if !given.is_instance_of::<PyString>() {
        if given
            .getattr_opt("fields")?
            .is_some_and(|fields| fields.is_instance_of::<PyDict>() || fields.hasattr("keys").unwrap_or(false))
        {
            // `descr` would leave out the names of nothing, which are gaps, and nobody writes those.
            return form(&given.getattr("descr")?);
        }
        // Such as `numpy.dtype("<f4")`, `numpy.float32` or `torch.float32`.
        let name = given.getattr_opt("str")?.filter(|name| name.is_instance_of::<PyString>());
        let name = name.map_or_else(|| given.getattr_opt("__name__"), |name| Ok(Some(name)))?;
        return form(name.map_or_else(|| given.str().map(Bound::into_any), Ok)?.as_any());
    }
    let name: String = given.extract()?;
    let name = name.strip_prefix("torch.").unwrap_or(&name);
    let known = match name {
        "str" | "string" => Some(Kind::Text),
        "bytes" => Some(Kind::Blobs),
        "float" => Some(Kind::Number(DType::Float64)),
        "int" => Some(Kind::Number(DType::Int64)),
        "complex" => Some(Kind::Number(DType::Complex128)),
        "bool_" => Some(Kind::Number(DType::Bool)),
        "O" | "object" => {
            let text = "there are no objects of Python in Zarr. Text has the type \"str\"";
            return Err(PyTypeError::new_err(text));
        }
        "int2" | "int4" | "uint2" | "uint4" => return Ok(Form::version_3(&name.into())?),
        _ => DType::named(name).map(Kind::Number),
    };
    if let Some(kind) = known {
        return Ok(kind.into());
    }
    if name.starts_with("datetime64[") || name.starts_with("timedelta64[") {
        return Ok(Form { time: Some(name.to_owned()), ..Kind::Number(DType::Int64).into() });
    }
    let name = if name.starts_with(['<', '>', '|']) { name.to_owned() } else { format!("<{name}") };
    Ok(Form::version_2(&name.into())?)
}

fn record(fields: Vec<(String, Form, Vec<usize>)>) -> PyResult<Form> {
    let (mut start, mut made) = (0, Vec::<Field>::new());
    for (name, form, shape) in fields {
        let form = Form { inner: [shape, form.inner].concat(), ..form };
        let size = form.size().ok_or_else(|| argument!("the field {name} has text of any length"))?;
        if name.is_empty() || size == 0 || made.iter().any(|field| field.name == name) {
            return Err(argument!("the field {name:?} has no name of its own, or no bytes").into());
        }
        made.push(Field { name, start, form });
        start += size;
    }
    if made.is_empty() {
        return Err(argument!("a record has no fields").into());
    }
    Ok(Form { fields: made.into(), ..Kind::Record(start).into() })
}

/// The type of values that become a new array, and their shape, which ends with that of a single one.
pub fn form_of(given: &Bound<'_, PyAny>) -> PyResult<(Form, Vec<usize>)> {
    if let Ok(dict) = given.cast::<PyDict>() {
        let (mut fields, mut shape) = (Vec::new(), None);
        for (name, values) in dict {
            let (form, found) = form_of(&values)?;
            let outer = &found[..found.len() - form.inner.len()];
            check_shape(outer, shape.get_or_insert(outer.to_vec()))?;
            fields.push((name.extract()?, form, Vec::new()));
        }
        return Ok((record(fields)?, shape.unwrap_or_default()));
    }
    if let Some(dtype) = given.getattr_opt("dtype")? {
        let shape = given.getattr("shape")?.extract()?;
        let kind: Option<String> = dtype.getattr_opt("kind")?.and_then(|kind| kind.extract().ok());
        // Text of NumPy has room for the longest one, or is of any length already.
        return match kind.as_deref() {
            Some("T") => Ok((Kind::Text.into(), shape)),
            Some("O") => Ok((form_of(&listed(given)?)?.0, shape)),
            // A type such as that of every big number in a file is only the way in which NumPy has them.
            _ => {
                let form = form(&dtype)?.with_order(false);
                let shape = [shape, form.inner.clone()].concat();
                Ok((form, shape))
            }
        };
    }
    let mut kind = None;
    let shape = flatten(given, &mut |value| {
        let found = match value {
            _ if value.is_instance_of::<PyString>() => Kind::Text,
            _ if value.is_instance_of::<PyBytes>() => Kind::Blobs,
            _ if value.is_instance_of::<PyBool>() => Kind::Number(DType::Bool),
            _ if value.is_instance_of::<PyInt>() => Kind::Number(DType::Int64),
            _ if value.is_instance_of::<PyFloat>() => Kind::Number(DType::Float64),
            _ => {
                let text = format!("{} is no tensor, and has no numbers or text", value.get_type().name()?);
                return Err(PyTypeError::new_err(text));
            }
        };
        match kind.replace(found) {
            Some(before) if before != found => Err(PyTypeError::new_err("a list has values of different types")),
            _ => Ok(()),
        }
    })?;
    let kind = kind.ok_or_else(|| PyTypeError::new_err("an empty list has no type"))?;
    Ok((kind.into(), shape))
}
