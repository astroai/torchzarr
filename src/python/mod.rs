//! The classes for Python.

mod plain;
mod select;
mod values;

use std::iter;
use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::Arc;

use bolide_base::python::{Library, View};
use bolide_base::{Array as Memory, DType, Error, pool, recent};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyKeyError, PyOSError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::{Array, Form, Kind, Node, Span, ask_all};
use select::{Boxes, Selection};
use values::Values;

/// What tensors are made, where, and by how many threads.
#[derive(Clone)]
struct Goal {
    library: Library,
    /// A device of PyTorch, if it is not the memory of this computer.
    device: Option<Arc<Py<PyAny>>>,
}

impl Goal {
    fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        let Some(device) = device else { return Ok(Goal { library, device: None }) };
        if library != Library::PyTorch {
            return Err(PyTypeError::new_err(
                "device is for tensors of PyTorch. jax.device_put brings arrays of JAX to a GPU",
            ));
        }
        let device = device.py().import("torch")?.getattr("device")?.call1((device,))?;
        let is_here = device.getattr("type")?.extract::<String>()? == "cpu";
        Ok(Goal { library, device: (!is_here).then(|| Arc::new(device.unbind())) })
    }

    /// The same, unless somebody wants something else for one read.
    fn or(&self, library: Option<Bound<'_, PyAny>>, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        if library.is_none() && device.is_none() {
            return Ok(self.clone());
        }
        let library = library.map_or(Ok(self.library), |library| Library::of(&library))?;
        Goal::new(library, device)
    }

    fn give<'py>(&self, py: Python<'py>, memory: Memory) -> PyResult<Bound<'py, PyAny>> {
        match &self.device {
            Some(device) => memory.into_torch_on(device.bind(py)),
            None => memory.into_python(py, self.library),
        }
    }
}

/// What was given to `open`, for another process, and what to make of it.
struct Root {
    source: Py<PyAny>,
    goal: Goal,
}

/// A group of Zarr: arrays, other groups and attributes.
#[pyclass(frozen, module = "torchzarr")]
struct Group {
    root: Arc<Root>,
    group: crate::Group,
    /// Its place in what was opened.
    place: String,
}

/// An array in a store. An index such as `array[100:200, 50]` reads that part of it.
#[pyclass(frozen, module = "torchzarr")]
struct Dataset {
    root: Arc<Root>,
    array: Array,
    place: String,
    /// The names of the field that this is, from the outermost record on, or none if this is all of the array.
    fields: Vec<String>,
}

/// A path as Python has it, or an address as text.
#[derive(IntoPyObject)]
enum Name {
    Path(PathBuf),
    Address(String),
}

fn name(path: &Path) -> Name {
    match path.to_str() {
        // The path of something in a store has the signs of this system between its parts.
        Some(address) if address.contains("://") => Name::Address(address.replace(MAIN_SEPARATOR, "/")),
        _ => Name::Path(path.to_owned()),
    }
}

/// A read of rows, as [`Array::read_rows`] wants it. Values of any length have a row each.
struct Rows<'a> {
    array: &'a Array,
    axes: usize,
    rows: Vec<u64>,
    section: &'a [Span],
    shape: &'a [usize],
}

impl<'a> Rows<'a> {
    fn new(array: &'a Array, selection: &'a Selection) -> PyResult<Rows<'a>> {
        let (axes, rows, section) = match array.form.kind.is_any_length() {
            true => (array.shape.len(), selection.values(&array.shape)?, &[][..]),
            false => selection.rows(&array.shape)?,
        };
        Ok(Rows { array, axes, rows, section, shape: &selection.shape })
    }

    fn read(&self, out: &mut [u8], threads: usize) -> bolide_base::Result<()> {
        self.array.read_rows(self.axes, &self.rows, self.section, out, threads)
    }

    fn values(&self, threads: usize) -> bolide_base::Result<Values> {
        let (form, shape) = (&self.array.form, self.shape);
        if !form.kind.is_any_length() {
            return Values::read(form, shape, threads, |bytes| self.read(bytes, threads));
        }
        let values = self.array.any_length(&self.rows, threads)?;
        Ok(match form.kind {
            Kind::Blobs => Values::Blobs(values, shape.to_vec()),
            _ => {
                let texts = values.into_iter().map(|text| String::from_utf8_lossy_owned(text));
                Values::Texts(texts.collect(), shape.to_vec())
            }
        })
    }
}

/// Check that a tensor of the caller has the type and the shape of a result.
fn check_out(view: &View, dtype: DType, shape: &[usize]) -> PyResult<()> {
    if view.dtype() == dtype && view.shape() == shape && !view.is_swapped() {
        return Ok(());
    }
    Err(Error::Argument(format!(
        "out is a tensor of {} with the shape {:?}, and has to be one of {} with the shape {shape:?}",
        view.dtype().name(),
        view.shape(),
        dtype.name()
    )))?
}

/// Fill the tensor of the caller, or make new ones.
fn fill<'py>(
    py: Python<'py>,
    out: Option<Bound<'py, PyAny>>,
    goal: &Goal,
    (form, shape): (&Form, &[usize]),
    threads: usize,
    read: impl FnOnce(&mut [u8]) -> bolide_base::Result<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(out) = out {
        let Ok(dtype) = form.dtype() else {
            return Err(PyTypeError::new_err("out is for numbers, and not for text or records. A field of records can go there"));
        };
        let mut view = View::of(&out)?;
        check_out(&view, dtype, &[shape, &form.inner].concat())?;
        let bytes = view.bytes_mut()?;
        away(py, || read(bytes))?;
        return Ok(out);
    }
    away(py, || Values::read(form, shape, threads, read))?.give(py, goal)
}

impl Dataset {
    fn get<'py>(
        &self,
        key: &Bound<'py, PyAny>,
        out: Option<Bound<'py, PyAny>>,
        goal: &Goal,
        threads: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (py, array) = (key.py(), &self.array);
        let selection = Selection::of(key, &array.shape)?;
        let rows = Rows::new(array, &selection)?;
        match out {
            Some(_) => fill(py, out, goal, (&array.form, rows.shape), threads, |bytes| rows.read(bytes, threads)),
            None => away(py, || rows.values(threads))?.give(py, goal),
        }
    }

    /// One field of the records.
    fn field<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        if !self.array.form.fields.iter().any(|field| field.name == name) {
            return Err(PyKeyError::new_err(format!("{} has no field with the name {name}", self.place)));
        }
        let fields = [&*self.fields, &[name.to_owned()]].concat();
        let (root, array) = (self.root.clone(), self.array.field(name)?);
        Ok(Bound::new(py, Dataset { root, array, place: self.place.clone(), fields })?.into_any())
    }
}

#[pymethods]
impl Dataset {
    #[getter]
    fn path(&self) -> Name {
        name(self.array.path())
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.array.shape)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.array.shape.len()
    }

    /// The name of the type of the numbers, or "str", "bytes" or "record".
    #[getter]
    fn dtype(&self) -> &'static str {
        match self.array.form.kind {
            Kind::Number(dtype) => dtype.name(),
            Kind::Blobs => "bytes",
            Kind::Record(_) => "record",
            _ => "str",
        }
    }

    /// The names of the fields of records, each of which is a `Dataset` of its own, as in `array["name"]`.
    #[getter]
    fn fields(&self) -> Vec<&str> {
        self.array.form.fields.iter().map(|field| &*field.name).collect()
    }

    /// The shape of a single value. Only raw bytes and arrays in records have axes, which follow those of the array.
    #[getter]
    fn value_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.array.form.inner)
    }

    /// What the numbers are if they stand for times, such as "datetime64[ns]", which is int64 in a tensor.
    #[getter]
    fn time_type(&self) -> Option<&str> {
        self.array.form.time.as_deref()
    }

    /// The shape of the parts that are compressed on their own.
    #[getter]
    fn chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.array.chunks())
    }

    /// The shape of what one file has, if it has several chunks, or None.
    #[getter]
    fn shards<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.array.shards().map(|shards| PyTuple::new(py, shards)).transpose()
    }

    /// The names of the axes, if the file has them.
    #[getter]
    fn dimensions(&self) -> Vec<String> {
        self.array.dimensions.clone()
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::dictionary(py, &self.array.attributes)
    }

    /// The number where nobody wrote anything, which often stands for "no value" as well, or None. It is not applied.
    #[getter]
    fn fill_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        plain::fill(py, &self.array)
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.array.shape.first();
        first.copied().ok_or_else(|| PyTypeError::new_err("an array without axes has no length"))
    }

    fn __bool__(&self) -> bool {
        true
    }

    /// A part of the array, or a field of its records.
    fn __getitem__<'py>(&self, key: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(name) = key.cast::<PyString>() {
            return self.field(key.py(), name.to_str()?);
        }
        self.get(key, None, &self.root.goal, pool::available())
    }

    /// Read a part, or all without an index. Text comes as lists, and records as a dict with a tensor for each field.
    ///
    /// Args:
    ///     index: what else stands in the brackets.
    ///     out: a tensor of any library for the result, in the memory of the CPU.
    ///     library, device: something else than what `open` got.
    ///     threads: at most so many.
    #[pyo3(signature = (index=None, *, out=None, library=None, device=None, threads=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        index: Option<Bound<'py, PyAny>>,
        out: Option<Bound<'py, PyAny>>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let goal = self.root.goal.or(library, device)?;
        self.get(&index, out, &goal, threads.unwrap_or_else(pool::available))
    }

    /// Many boxes of the same size, for example random crops of an image, as one tensor with a new first axis.
    ///
    /// `starts` has a row for each box, with its first place on the first axes of the array. `size` is how long the box
    /// is on the last of these axes. The others are gone in the result. Of axes behind them, all is read.
    #[pyo3(signature = (starts, size, *, out=None, library=None, device=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn crops<'py>(
        &self,
        starts: &Bound<'py, PyAny>,
        size: Vec<usize>,
        out: Option<Bound<'py, PyAny>>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (array, goal) = (&self.array, self.root.goal.or(library, device)?);
        let boxes = Boxes::of(starts, &size, &array.shape)?;
        let threads = threads.unwrap_or_else(pool::available);
        fill(starts.py(), out, &goal, (&array.form, &boxes.shape), threads, |bytes| {
            array.read_boxes(&boxes.starts, &boxes.size, bytes, threads)
        })
    }

    fn __repr__(&self) -> String {
        let (shape, dtype) = (&self.array.shape, self.dtype());
        let place = iter::once(&self.place).chain(&self.fields).map(|name| format!("{name:?}")).collect::<Vec<_>>();
        format!(
            "<torchzarr.Dataset {}: shape {shape:?}, chunks {:?}, dtype {dtype}>",
            place.join(" "),
            self.array.chunks()
        )
    }

    /// For another process, which opens the store again.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        reduce(py, &self.root, &self.place, &self.fields)
    }
}

/// What makes the same again from what was given to `open`.
fn reduce<'py>(py: Python<'py>, root: &Root, place: &str, fields: &[String]) -> PyResult<Bound<'py, PyTuple>> {
    let again = py.import("torchzarr._native")?.getattr("_again")?;
    let device = root.goal.device.as_ref().map(|device| device.bind(py).str()).transpose()?;
    (again, (&root.source, root.goal.library.name(), device, place, fields).into_pyobject(py)?).into_pyobject(py)
}

/// Something in a store that has come from another process.
#[pyfunction]
fn _again<'py>(
    source: &Bound<'py, PyAny>,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    place: &str,
    fields: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let root = open(source, library, device)?;
    let all = if place.is_empty() { root } else { root.get_item(place)? };
    fields.iter().try_fold(all, |array, name| array.get_item(name))
}

fn object<'py>(py: Python<'py>, root: &Arc<Root>, node: Node, place: String) -> PyResult<Bound<'py, PyAny>> {
    let root = root.clone();
    Ok(match node {
        Node::Group(group) => Bound::new(py, Group { root, group, place })?.into_any(),
        Node::Array(array) => Bound::new(py, Dataset { root, array: *array, place, fields: Vec::new() })?.into_any(),
    })
}

impl Group {
    /// The names of everything in this group, and whether each is a group.
    fn nodes(&self, py: Python<'_>) -> PyResult<Vec<(String, bool)>> {
        away(py, || {
            let names = self.group.names()?;
            let asked: Vec<_> = names.iter().map(|name| self.group.ask(name)).collect();
            let kinds = names.into_iter().map(|name| {
                let is_group = self.group.has_group(&name);
                let is_there = is_group || self.group.has_array(&name);
                is_there.then_some((name, is_group))
            });
            let kinds = kinds.flatten().collect();
            drop(asked);
            Ok(kinds)
        })
    }

    fn names(&self, py: Python<'_>, are_groups: bool) -> PyResult<Vec<String>> {
        let nodes = self.nodes(py)?.into_iter().filter(|(_, is_group)| *is_group == are_groups);
        Ok(nodes.map(|(name, _)| name).collect())
    }

    /// Several arrays by their names.
    fn find_all(&self, py: Python<'_>, names: &[String]) -> PyResult<Vec<Array>> {
        let found = away(py, || {
            let _asked: Vec<_> = names.iter().map(|name| self.group.ask(name)).collect();
            names.iter().map(|name| self.group.find_node(name)).collect::<bolide_base::Result<Vec<_>>>()
        })?;
        let arrays = names.iter().zip(found).map(|(name, node)| match node {
            Some(Node::Array(array)) => Ok(*array),
            Some(Node::Group(_)) => Err(PyTypeError::new_err(format!("{name:?} is a group, and not an array"))),
            None => Err(PyKeyError::new_err(name.clone())),
        });
        arrays.collect()
    }
}

#[pymethods]
impl Group {
    #[getter]
    fn path(&self) -> Name {
        name(self.group.path())
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::dictionary(py, self.group.attributes())
    }

    /// The names of the arrays in this group.
    #[getter]
    fn arrays(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.names(py, false)
    }

    /// The names of the groups in this one.
    #[getter]
    fn groups(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        self.names(py, true)
    }

    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        Ok(self.nodes(py)?.into_iter().map(|(name, _)| name).collect())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyList::new(py, self.keys(py)?)?.try_iter()?.into_any())
    }

    /// An array or a group by its name, which can have several parts, as in "surface/temperature".
    fn __getitem__<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyAny>> {
        let find = || {
            let _asked = self.group.ask(path);
            // A name that cannot be inside of a group is not there either.
            if is_name(path) { self.group.find_node(path) } else { Ok(None) }
        };
        let node = away(py, find)?.ok_or_else(|| {
            PyKeyError::new_err(format!("{} has nothing with the name {path}", self.group.path().display()))
        })?;
        let place = if self.place.is_empty() { path.to_owned() } else { format!("{}/{path}", self.place) };
        object(py, &self.root, node, place)
    }

    fn __contains__(&self, py: Python<'_>, path: &str) -> PyResult<bool> {
        away(py, || Ok(is_name(path) && self.group.find_node(path)?.is_some()))
    }

    /// The same part of several arrays at once, such as the variables of a forecast at some times: a dict with a tensor
    /// for each name. A server gets the questions for all of them together.
    #[pyo3(signature = (names, index=None, *, library=None, device=None, threads=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Bound<'py, PyAny>>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let goal = self.root.goal.or(library, device)?;
        let threads = threads.unwrap_or_else(pool::available);
        let arrays = self.find_all(py, &names)?;
        let selections = arrays.iter().map(|array| Selection::of(&index, &array.shape));
        let selections: Vec<_> = selections.collect::<PyResult<_>>()?;
        let rows = arrays.iter().zip(&selections).map(|(array, selection)| Rows::new(array, selection));
        let rows: Vec<_> = rows.collect::<PyResult<_>>()?;
        let read = away(py, || {
            let parts = rows.iter().filter(|rows| !rows.array.form.kind.is_any_length());
            let parts = parts.map(|rows| (rows.array, rows.axes, &*rows.rows, rows.section));
            let _asked = ask_all(&parts.collect::<Vec<_>>());
            rows.iter().map(|rows| rows.values(threads)).collect::<bolide_base::Result<Vec<_>>>()
        })?;
        let dict = PyDict::new(py);
        for (name, values) in names.iter().zip(read) {
            dict.set_item(name, values.give(py, &goal)?)?;
        }
        Ok(dict)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = if self.place.is_empty() { self.group.path().display().to_string() } else { self.place.clone() };
        match self.nodes(py) {
            Ok(nodes) => {
                let groups = nodes.iter().filter(|(_, is_group)| *is_group).count();
                Ok(format!("<torchzarr.Group {name:?}: {} arrays, {groups} groups>", nodes.len() - groups))
            }
            // Not every server says what it has.
            Err(error) if error.is_instance_of::<PyOSError>(py) => Ok(format!("<torchzarr.Group {name:?}>")),
            Err(error) => Err(error),
        }
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        reduce(py, &self.root, &self.place, &[])
    }
}

/// Whether something in a group can have this name.
fn is_name(path: &str) -> bool {
    let is_part = |part: std::path::Component| matches!(part, std::path::Component::Normal(_));
    !path.is_empty() && Path::new(path).components().all(is_part)
}

/// Open a store of Zarr, version 2 or 3, or something in it: a `Group`, or a `Dataset` if there is an array.
///
/// It takes a path, an address such as "https://…" or "s3://…", a mapping of fsspec or a store of Zarr. `library` says
/// what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take. PyTorch can have them on
/// another `device`.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None))]
fn open<'py>(
    source: &Bound<'py, PyAny>,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let goal = Goal::new(library, device)?;
    // The other stores of Zarr are something to fsspec already.
    let is_local = source.get_type().name()?.to_str()? == "LocalStore";
    let given = if is_local { Given::of(&source.getattr("root")?)? } else { Given::of(source)? };
    let node = away(source.py(), || match given {
        Given::Path(path) => Node::open(path),
        Given::Store(store, name) => Node::open_from(store, name),
        Given::Bytes(_) => Err(Error::Argument("a store of Zarr is a path, an address or a mapping, not bytes".into())),
    })?;
    let root = Arc::new(Root { source: source.clone().unbind(), goal });
    object(source.py(), &root, node, String::new())
}

/// Unpacked chunks that somebody has wanted twice stay in memory. This sets how many bytes they can take, which are 256 MB
/// otherwise.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Adds everything to a module. It relies on `gil_used` for the tensors.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<Group>()?;
    module.add_class::<Dataset>()?;
    module.add_function(wrap_pyfunction!(open, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_again, module)?)
}
