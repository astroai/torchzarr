//! The classes for Python.

mod ice;
mod new;
mod plain;
mod select;
mod take;
mod values;

use std::ffi::CString;
use std::iter;
use std::path::{MAIN_SEPARATOR, Path, PathBuf};
use std::sync::Arc;

use bolide_base::lock::Latest;
use bolide_base::python::{Goal, Library, View, known};
use bolide_base::{DType, Error, pool, recent};
use bolide_far::python::{Given, away};
use pyo3::exceptions::{PyKeyError, PyOSError, PyPermissionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

use crate::{Along, Array, Form, Ice, Kind, Map, Node, Span, Value, Zip, ask_all};
use new::New;
use select::{Boxes, Selection};
use take::Taken;
use values::Values;

/// Nobody wants a longer list of the lengths of chunks.
const MOST_FILES: usize = 1 << 24;

/// What was given to `open`, for another process, and what to make of it.
struct Root {
    source: Py<PyAny>,
    goal: Goal,
    is_writable: bool,
    /// The name of the version, if the store has several, and who has the chunks that are not in it.
    snapshot: Option<String>,
    elsewhere: Option<Py<PyAny>>,
}

impl Root {
    /// What somebody has just made, and can change.
    fn new(source: &Bound<'_, PyAny>, goal: Goal) -> Root {
        Root { source: source.clone().unbind(), goal, is_writable: true, snapshot: None, elsewhere: None }
    }

    fn check_writable(&self) -> PyResult<()> {
        match self.is_writable {
            true => Ok(()),
            false => Err(PyPermissionError::new_err("this is open for reading. open(…, mode=\"r+\") can change it")),
        }
    }
}

/// A group of Zarr: arrays, other groups and attributes.
#[pyclass(frozen, module = "torchzarr")]
struct Group {
    root: Arc<Root>,
    group: Latest<crate::Group>,
    /// Its place in what was opened.
    place: String,
}

/// An array in a store. An index such as `array[100:200, 50]` reads that part of it, or writes it.
#[pyclass(frozen, module = "torchzarr")]
struct Dataset {
    root: Arc<Root>,
    /// Another one takes its place when the shape or the attributes change.
    array: Latest<Array>,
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
            false => selection.rows(array)?,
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
                let texts = values.into_iter().map(|text| String::from_utf8_lossy(&text).into_owned());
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
            return Err(PyTypeError::new_err(
                "out is for numbers, and not for text or records. A field of records can go there",
            ));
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
        let (py, array) = (key.py(), &self.array.get());
        let selection = Selection::of(key, &array.shape)?;
        let rows = Rows::new(array, &selection)?;
        match out {
            Some(_) => fill(py, out, goal, (&array.form, rows.shape), threads, |bytes| rows.read(bytes, threads)),
            None => away(py, || rows.values(threads))?.give(py, goal),
        }
    }

    fn check_writable(&self) -> PyResult<()> {
        self.root.check_writable()?;
        match self.fields.is_empty() {
            true => Ok(()),
            false => Err(PyValueError::new_err("a field of records is written together with the others")),
        }
    }

    fn set(&self, key: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>, threads: usize) -> PyResult<()> {
        self.check_writable()?;
        let array = self.array.get();
        let selection = Selection::of(key, &array.shape)?;
        let taken = Taken::of(values, &array.form, &selection.shape)?;
        away(key.py(), || write(&array, &selection.along(), &taken, threads))
    }

    /// Put another array in the place of this one.
    fn change(&self, py: Python<'_>, change: impl FnOnce(&Array) -> bolide_base::Result<Array> + Send) -> PyResult<()> {
        self.check_writable()?;
        let array = away(py, || change(&self.array.get()))?;
        self.array.replace(Arc::new(array));
        Ok(())
    }

    /// One field of the records.
    fn field<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let array = self.array.get();
        if !array.form.fields.iter().any(|field| field.name == name) {
            return Err(PyKeyError::new_err(format!("{} has no field with the name {name}", self.place)));
        }
        let fields = [&*self.fields, &[name.to_owned()]].concat();
        let (root, array) = (self.root.clone(), Latest::new(Arc::new(array.field(name)?)));
        Ok(Bound::new(py, Dataset { root, array, place: self.place.clone(), fields })?.into_any())
    }
}

#[pymethods]
impl Dataset {
    /// The name of the version that this is, if the store is one of Icechunk. `open` finds the same version with it.
    #[getter]
    fn snapshot(&self) -> Option<&str> {
        self.root.snapshot.as_deref()
    }

    #[getter]
    fn path(&self) -> Name {
        name(self.array.get().path())
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.array.get().shape)
    }

    #[getter]
    fn ndim(&self) -> usize {
        self.array.get().shape.len()
    }

    /// The name of the type of the numbers, or "str", "bytes" or "record".
    #[getter]
    fn dtype(&self) -> &'static str {
        match self.array.get().form.kind {
            Kind::Number(dtype) => dtype.name(),
            Kind::Blobs => "bytes",
            Kind::Record(_) => "record",
            _ => "str",
        }
    }

    /// The names of the fields of records, each of which is a `Dataset` of its own, as in `array["name"]`.
    #[getter]
    fn fields(&self) -> Vec<String> {
        self.array.get().form.fields.iter().map(|field| field.name.clone()).collect()
    }

    /// The shape of a single value. Only raw bytes and arrays in records have axes, which follow those of the array.
    #[getter]
    fn value_shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.array.get().form.inner)
    }

    /// What the numbers are if they stand for times, such as "datetime64[ns]", which is int64 in a tensor.
    #[getter]
    fn time_type(&self) -> Option<String> {
        self.array.get().form.time.clone()
    }

    /// The shape of the parts that are compressed on their own. If they do not all have the same, there is a tuple for each
    /// axis, with the length of every chunk.
    #[getter]
    fn chunks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let array = self.array.get();
        if array.shards().is_none() { lengths(py, &array, array.chunks()) } else { PyTuple::new(py, array.chunks()) }
    }

    /// The shape of what one file has, if it has several chunks, or None. If they do not all have the same, this is as for
    /// `chunks`.
    #[getter]
    fn shards<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let array = self.array.get();
        array.shards().map(|shards| lengths(py, &array, &shards)).transpose()
    }

    /// The names of the axes, if the file has them.
    #[getter]
    fn dimensions(&self) -> Vec<String> {
        self.array.get().dimensions.clone()
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::dictionary(py, &self.array.get().attributes)
    }

    /// Give it these attributes in place of all that it has.
    #[setter]
    fn set_attributes(&self, py: Python<'_>, attributes: &Bound<'_, PyDict>) -> PyResult<()> {
        let attributes = map_of(attributes)?;
        self.change(py, |array| array.with_attributes(&attributes))
    }

    /// Change some of the attributes, or add new ones.
    fn update_attributes(&self, py: Python<'_>, attributes: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut all = Map::clone(&self.array.get().attributes);
        all.extend(map_of(attributes)?);
        self.change(py, |array| array.with_attributes(&all))
    }

    /// The number where nobody wrote anything, which often stands for "no value" as well, or None. It is not applied.
    #[getter]
    fn fill_value<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        plain::fill(py, &self.array.get())
    }

    fn __len__(&self) -> PyResult<usize> {
        let first = self.array.get().shape.first().copied();
        first.ok_or_else(|| PyTypeError::new_err("an array without axes has no length"))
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
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let index = index.unwrap_or_else(|| py.Ellipsis().into_bound(py));
        let goal = self.root.goal.or(library, device)?;
        self.get(&index, out, &goal, threads.unwrap_or_else(pool::available))
    }

    /// Write a tensor of the shape and the type of this part, or a single number for all of it. Every chunk is written
    /// again as a whole, so that parts that are whole chunks take the least time.
    fn __setitem__(&self, key: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>) -> PyResult<()> {
        self.set(key, values, pool::available())
    }

    /// The same with at most so many `threads`.
    #[pyo3(signature = (index, values, *, threads=None))]
    fn write(&self, index: &Bound<'_, PyAny>, values: &Bound<'_, PyAny>, threads: Option<usize>) -> PyResult<()> {
        self.set(index, values, threads.unwrap_or_else(pool::available))
    }

    /// Make the array longer along an axis, and write these values there. Others who append at the same time, also from
    /// other processes, wait for each other.
    #[pyo3(signature = (values, axis=0, *, threads=None))]
    fn append(&self, values: &Bound<'_, PyAny>, axis: usize, threads: Option<usize>) -> PyResult<()> {
        let array = self.array.get();
        let shape = take::form_of(values)?.1;
        let shape = &shape[..shape.len().saturating_sub(array.form.inner.len())];
        let has_places = |(other, (new, old)): (usize, (&usize, &usize))| other == axis || new == old;
        let is_right = shape.len() == array.shape.len() && shape.iter().zip(&array.shape).enumerate().all(has_places);
        if !is_right || axis >= shape.len() {
            let text = format!("{shape:?} does not follow {:?} along the axis {axis}", array.shape);
            return Err(PyValueError::new_err(text));
        }
        let taken = Taken::of(values, &array.form, shape)?;
        let threads = threads.unwrap_or_else(pool::available);
        let write = |longer: &Array, places: &[Along]| write(longer, places, &taken, threads);
        self.change(values.py(), |array| array.appended(axis, shape[axis], write))
    }

    /// Give the array another shape with as many axes. What is not inside of it any more is gone.
    fn resize(&self, py: Python<'_>, shape: &Bound<'_, PyAny>) -> PyResult<()> {
        let shape = shape.extract::<usize>().map_or_else(|_| shape.extract(), |length| Ok(vec![length]))?;
        self.change(py, |array| array.resized(&shape, pool::available()))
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
        library: Option<Library>,
        device: Option<Bound<'py, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (array, goal) = (&self.array.get(), self.root.goal.or(library, device)?);
        let boxes = Boxes::of(starts, &size, &array.shape)?;
        let threads = threads.unwrap_or_else(pool::available);
        fill(starts.py(), out, &goal, (&array.form, &boxes.shape), threads, |bytes| {
            array.read_boxes(&boxes.starts, &boxes.size, bytes, threads)
        })
    }

    fn __repr__(&self) -> String {
        let (array, dtype) = (self.array.get(), self.dtype());
        let shape = &array.shape;
        let place = iter::once(&self.place).chain(&self.fields).map(|name| format!("{name:?}")).collect::<Vec<_>>();
        let of = if array.is_uneven() { "of at most " } else { "" };
        let chunks = array.chunks();
        format!("<torchzarr.Dataset {}: shape {shape:?}, chunks {of}{chunks:?}, dtype {dtype}>", place.join(" "))
    }

    /// For another process, which opens the store again.
    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        reduce(py, &self.root, &self.place, &self.fields)
    }
}

/// The shape of all files, or the lengths of each along every axis.
fn lengths<'py>(py: Python<'py>, array: &Array, all: &[usize]) -> PyResult<Bound<'py, PyTuple>> {
    let Some(lengths) = array.lengths(MOST_FILES)? else { return PyTuple::new(py, all) };
    PyTuple::new(py, lengths.into_iter().map(|lengths| PyTuple::new(py, lengths)).collect::<PyResult<Vec<_>>>()?)
}

fn write(array: &Array, places: &[Along], taken: &Taken, threads: usize) -> bolide_base::Result<()> {
    match taken {
        Taken::AnyLength(values) => array.write_any_length(places, values, threads),
        _ => array.write(places, taken.bytes()?, threads),
    }
}

/// Attributes, or an error if a description cannot have them.
fn map_of(attributes: &Bound<'_, PyDict>) -> PyResult<Map> {
    match take::json(attributes, Kind::Text)? {
        Value::Object(map) => Ok(map),
        _ => Ok(Map::new()),
    }
}

/// What makes the same again from what was given to `open`.
fn reduce<'py>(py: Python<'py>, root: &Root, place: &str, fields: &[String]) -> PyResult<Bound<'py, PyTuple>> {
    let again = py.import("torchzarr._native")?.getattr("_again")?;
    let (library, device) = root.goal.names(py)?;
    let mode = if root.is_writable { "r+" } else { "r" };
    let version = (&root.snapshot, &root.elsewhere);
    (again, (&root.source, library, device, mode, place, fields, version).into_pyobject(py)?).into_pyobject(py)
}

/// Something in a store that has come from another process.
#[pyfunction]
fn _again<'py>(
    source: &Bound<'py, PyAny>,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    mode: &str,
    place: &str,
    fields: Vec<String>,
    version: (Option<String>, Option<Bound<'py, PyAny>>),
) -> PyResult<Bound<'py, PyAny>> {
    let root = open(source, library, device, mode, None, None, version.0, version.1)?;
    let all = if place.is_empty() { root } else { root.get_item(place)? };
    fields.iter().try_fold(all, |array, name| array.get_item(name))
}

/// What `open` and the other functions give back.
fn first<'py>(py: Python<'py>, root: Root, node: Node) -> PyResult<Bound<'py, PyAny>> {
    // Whoever is inside of a store of zarr-python knows the store.
    let source = root.source.bind(py);
    let place = source.getattr_opt("store_path")?.unwrap_or_else(|| source.clone());
    let store = place.getattr_opt("store")?.unwrap_or(place);
    if store.get_type().name()? == "IcechunkStore" {
        node.grow_first();
    }
    object(py, &Arc::new(root), node, String::new())
}

fn object<'py>(py: Python<'py>, root: &Arc<Root>, node: Node, place: String) -> PyResult<Bound<'py, PyAny>> {
    let root = root.clone();
    Ok(match node {
        Node::Group(group) => Bound::new(py, Group { root, group: Latest::new(Arc::new(group)), place })?.into_any(),
        Node::Array(array) => {
            Bound::new(py, Dataset { root, array: Latest::new(Arc::from(array)), place, fields: Vec::new() })?
                .into_any()
        }
    })
}

impl Group {
    /// The names of everything in this group, and whether each is a group.
    fn nodes(&self, py: Python<'_>) -> PyResult<Vec<(String, bool)>> {
        let group = self.group.get();
        away(py, || {
            let names = group.names()?;
            let asked: Vec<_> = names.iter().map(|name| group.ask(name)).collect();
            let kinds = names.into_iter().map(|name| {
                let is_group = group.has_group(&name);
                let is_there = is_group || group.has_array(&name);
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

    /// The place of something in this group.
    fn place_of(&self, name: &str) -> String {
        if self.place.is_empty() { name.to_owned() } else { format!("{}/{name}", self.place) }
    }

    fn change(&self, py: Python<'_>, attributes: &Map) -> PyResult<()> {
        self.root.check_writable()?;
        let group = away(py, || self.group.get().with_attributes(attributes))?;
        self.group.replace(Arc::new(group));
        Ok(())
    }

    /// Several arrays by their names.
    fn find_all(&self, py: Python<'_>, names: &[String]) -> PyResult<Vec<Array>> {
        let group = self.group.get();
        let found = away(py, || {
            let _asked: Vec<_> = names.iter().map(|name| group.ask(name)).collect();
            names.iter().map(|name| group.find_node(name)).collect::<bolide_base::Result<Vec<_>>>()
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
        name(self.group.get().path())
    }

    /// The name of the version that this is, if the store is one of Icechunk. `open` finds the same version with it.
    #[getter]
    fn snapshot(&self) -> Option<&str> {
        self.root.snapshot.as_deref()
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        plain::dictionary(py, self.group.get().attributes())
    }

    /// Give it these attributes in place of all that it has.
    #[setter]
    fn set_attributes(&self, py: Python<'_>, attributes: &Bound<'_, PyDict>) -> PyResult<()> {
        self.change(py, &map_of(attributes)?)
    }

    /// Change some of the attributes, or add new ones.
    fn update_attributes(&self, py: Python<'_>, attributes: &Bound<'_, PyDict>) -> PyResult<()> {
        let mut all = self.group.get().attributes().clone();
        all.extend(map_of(attributes)?);
        self.change(py, &all)
    }

    /// Make a new group in this one. A name with several parts makes those in front of the last one as well. With
    /// `overwrite`, whatever is there is removed first.
    #[pyo3(signature = (name, *, attributes=None, overwrite=false))]
    fn create_group<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        attributes: Option<&Bound<'py, PyDict>>,
        overwrite: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.root.check_writable()?;
        let (parent, attributes) = (self.group.get(), attributes.map_or_else(|| Ok(Map::new()), map_of)?);
        let group = away(py, || parent.create_group(name, &attributes, overwrite))?;
        object(py, &self.root, Node::Group(group), self.place_of(name))
    }

    /// Make a new array in this group, from a tensor or anything else with numbers or text, or from a `shape` and a `dtype`.
    ///
    /// Args:
    ///     data: the values, or None for an array that has none yet. A dict with a tensor for each field makes records.
    ///     dtype: a name such as "float32", "datetime64[ns]", "str" or "bytes", or a type of PyTorch or NumPy.
    ///     chunks: the shape of the parts that are compressed on their own, or a single number for all axes. A list for an
    ///         axis has the length of every chunk.
    ///     shards: the shape of what one file has, if that is several chunks, or lists in the same way.
    ///     codecs: what happens to every chunk, one after the other: names such as "blosc", dicts as in the files, or codecs
    ///         of zarr-python and numcodecs. It is "zstd" if nobody says anything, and nothing for an empty list.
    ///     fill_value: the value of all chunks that nobody writes.
    ///     order: "F" if the first axis of a chunk is the one that changes first.
    ///     separator: "/" or ".", which stands between the numbers in the names of the files.
    ///     dimensions: the names of the axes.
    ///     overwrite: whether to remove whatever has this name.
    #[pyo3(signature = (name, data=None, *, shape=None, dtype=None, chunks=None, shards=None, codecs=None,
        fill_value=None, order="C", separator=None, dimensions=None, attributes=None, overwrite=false, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn create_array<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        data: Option<Bound<'py, PyAny>>,
        shape: Option<Bound<'py, PyAny>>,
        dtype: Option<Bound<'py, PyAny>>,
        chunks: Option<Bound<'py, PyAny>>,
        shards: Option<Bound<'py, PyAny>>,
        codecs: Option<Bound<'py, PyAny>>,
        fill_value: Option<Bound<'py, PyAny>>,
        order: &str,
        separator: Option<char>,
        dimensions: Option<Vec<Option<String>>>,
        attributes: Option<Bound<'py, PyDict>>,
        overwrite: bool,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.root.check_writable()?;
        let given = New { data, shape, dtype, chunks, shards, codecs, fill_value, dimensions, attributes };
        let (about, taken) = given.describe(order, separator)?;
        let (group, threads) = (self.group.get(), threads.unwrap_or_else(pool::available));
        let array = away(py, || {
            let array = group.create_array(name, &about, overwrite)?;
            fill_new(&array, taken.as_ref(), threads)?;
            Ok(array)
        })?;
        object(py, &self.root, Node::Array(array.into()), self.place_of(name))
    }

    /// Remove an array or a group, with everything in it.
    fn __delitem__(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        self.root.check_writable()?;
        if !self.__contains__(py, path)? {
            return Err(PyKeyError::new_err(path.to_owned()));
        }
        let group = self.group.get();
        away(py, || group.remove(path))
    }

    /// Put the descriptions of everything in this group into one file, so that a server gets one question for all of them.
    /// This has to happen again after every change of a shape or an attribute.
    fn consolidate(&self, py: Python<'_>) -> PyResult<()> {
        self.root.check_writable()?;
        let group = self.group.get();
        away(py, || group.consolidate())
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
        let group = self.group.get();
        let find = || {
            let _asked = group.ask(path);
            // A name that cannot be inside of a group is not there either.
            if is_name(path) { group.find_node(path) } else { Ok(None) }
        };
        let node = away(py, find)?.ok_or_else(|| {
            PyKeyError::new_err(format!("{} has nothing with the name {path}", group.path().display()))
        })?;
        object(py, &self.root, node, self.place_of(path))
    }

    fn __contains__(&self, py: Python<'_>, path: &str) -> PyResult<bool> {
        let group = self.group.get();
        away(py, || Ok(is_name(path) && group.find_node(path)?.is_some()))
    }

    /// The same part of several arrays at once, such as the variables of a forecast at some times: a dict with a tensor
    /// for each name. A server gets the questions for all of them together.
    #[pyo3(signature = (names, index=None, *, library=None, device=None, threads=None))]
    fn read<'py>(
        &self,
        py: Python<'py>,
        names: Vec<String>,
        index: Option<Bound<'py, PyAny>>,
        library: Option<Library>,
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
        let name =
            if self.place.is_empty() { self.group.get().path().display().to_string() } else { self.place.clone() };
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
/// another `device`. With the `mode` "r+", it can also be changed.
///
/// Of a store of Icechunk, it opens the newest version of the branch "main", or that of another `branch`, a `tag` or a
/// `snapshot`. `elsewhere` says from where chunks may come that are not in the store: the begin of their addresses, a list
/// of them, or a dict that also says who has these files.
#[pyfunction]
#[pyo3(signature = (source, library=Library::PyTorch, device=None, mode="r", *, branch=None, tag=None, snapshot=None,
    elsewhere=None))]
#[allow(clippy::too_many_arguments)]
fn open<'py>(
    source: &Bound<'py, PyAny>,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    mode: &str,
    branch: Option<String>,
    tag: Option<String>,
    snapshot: Option<String>,
    elsewhere: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let (py, goal) = (source.py(), Goal::new(library, device)?);
    let is_writable = match mode {
        "r" => false,
        "r+" => true,
        _ => return Err(PyValueError::new_err(format!("the mode is \"r\" or \"r+\", and not {mode:?}"))),
    };
    let (given, is_zip) = (given(source)?, source.hasattr("read")?);
    let at = ice::at(branch, tag, snapshot)?;
    let is_version = at.is_some() || elsewhere.is_some();
    let (at, places) =
        (at.unwrap_or_default(), elsewhere.as_ref().map(ice::elsewhere).transpose()?.unwrap_or_default());
    let node = away(py, || match given {
        Given::Path(path) if is_version => Ice::open(&path, &at, places)?.node(path),
        Given::Store(store, name) if is_version => {
            Ice::open_from(store, &at, places).map_err(|error| error.at(&name))?.node(name)
        }
        Given::Bytes(_) if is_version => Err(Error::Argument("bytes have no versions".into())),
        Given::Path(path) => Node::open(path),
        // The file system of fsspec for zip files gives the files that are inside.
        Given::Store(store, name) if is_zip || name.ends_with(".zip") && !name.starts_with("zip://") => {
            Node::open_from(Arc::new(Zip::open_from(store).map_err(|error| error.at(&name))?), name)
        }
        Given::Store(store, name) => Node::open_from(store, name),
        Given::Bytes(bytes) => Node::open_from(Arc::new(Zip::of_bytes(bytes)?), "a zip file in memory"),
    })?;
    let snapshot = node.snapshot().map(str::to_owned);
    let (source, elsewhere) = (source.clone().unbind(), elsewhere.map(Bound::unbind));
    first(py, Root { source, goal, is_writable, snapshot, elsewhere }, node)
}

/// Whatever somebody gives for a store: also those of zarr-python, and places, groups and arrays in them.
fn given(source: &Bound<'_, PyAny>) -> PyResult<Given> {
    match source.get_type().name()?.to_str()? {
        "LocalStore" => Given::of(&source.getattr("root")?),
        // Python reads zip files too, but only it can write them.
        "ZipStore" if source.getattr("read_only")?.is_truthy()? && !source.getattr("path")?.is_none() => {
            Given::of(&source.getattr("path")?)
        }
        _ if ["store_path", "list_dir"].iter().any(|name| source.hasattr(name).unwrap_or(false))
            || source.hasattr("store")? && source.hasattr("path")? =>
        {
            static FIND: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
            Given::of(&function(source.py(), &FIND, ("stores", include_str!("stores.py")), "find")?.call1((source,))?)
        }
        _ => Given::of(source),
    }
}

/// A function of a file in Python that is a part of this library: the name and the text of that file, and its name.
fn function<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyAny>>,
    (file, text): (&str, &str),
    name: &str,
) -> PyResult<&'py Bound<'py, PyAny>> {
    let run = || {
        let [text, path, file] =
            [text, &format!("torchzarr/{file}.py"), &format!("torchzarr.{file}")].map(CString::new);
        Ok::<_, PyErr>(PyModule::from_code(py, &text?, &path?, &file?)?.getattr(name)?.unbind())
    };
    Ok(known(py, cell, run)?.bind(py))
}

fn no_store() -> Error {
    Error::Argument("new arrays need a path, an address or a mapping".into())
}

/// Make a new `Group`, for new arrays and other groups. With `overwrite`, a group or an array of Zarr that is
/// there is removed first. `library` and `device` are for what somebody reads from it.
#[pyfunction]
#[pyo3(signature = (path, library=Library::PyTorch, device=None, *, attributes=None, version=3, overwrite=false))]
fn create<'py>(
    path: &Bound<'py, PyAny>,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    attributes: Option<&Bound<'py, PyDict>>,
    version: u8,
    overwrite: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let (py, goal, place) = (path.py(), Goal::new(library, device)?, given(path)?);
    let attributes = attributes.map_or_else(|| Ok(Map::new()), map_of)?;
    let group = away(py, || match place {
        Given::Path(path) => crate::Group::create(path, version, &attributes, overwrite),
        Given::Store(store, name) => crate::Group::create_from(store, name, version, &attributes, overwrite),
        Given::Bytes(_) => Err(no_store()),
    })?;
    first(py, Root::new(path, goal), Node::Group(group))
}

/// Make a new array that is in no group, and otherwise as `Group.create_array` does.
#[pyfunction]
#[pyo3(signature = (path, data=None, *, shape=None, dtype=None, chunks=None, shards=None, codecs=None,
    fill_value=None, order="C", separator=None, dimensions=None, attributes=None, version=3, overwrite=false,
    threads=None))]
#[allow(clippy::too_many_arguments)]
fn create_array<'py>(
    path: &Bound<'py, PyAny>,
    data: Option<Bound<'py, PyAny>>,
    shape: Option<Bound<'py, PyAny>>,
    dtype: Option<Bound<'py, PyAny>>,
    chunks: Option<Bound<'py, PyAny>>,
    shards: Option<Bound<'py, PyAny>>,
    codecs: Option<Bound<'py, PyAny>>,
    fill_value: Option<Bound<'py, PyAny>>,
    order: &str,
    separator: Option<char>,
    dimensions: Option<Vec<Option<String>>>,
    attributes: Option<Bound<'py, PyDict>>,
    version: u8,
    overwrite: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let (py, place) = (path.py(), given(path)?);
    let given = New { data, shape, dtype, chunks, shards, codecs, fill_value, dimensions, attributes };
    let (about, taken) = given.describe(order, separator)?;
    let threads = threads.unwrap_or_else(pool::available);
    let array = away(py, || {
        let array = match place {
            Given::Path(path) => Array::create(path, version, &about, overwrite)?,
            Given::Store(store, name) => Array::create_from(store, name, version, &about, overwrite)?,
            Given::Bytes(_) => return Err(no_store()),
        };
        fill_new(&array, taken.as_ref(), threads)?;
        Ok(array)
    })?;
    first(py, Root::new(path, Goal::from(Library::PyTorch)), Node::Array(array.into()))
}

fn fill_new(array: &Array, taken: Option<&Taken>, threads: usize) -> bolide_base::Result<()> {
    let places: Vec<_> = array.shape.iter().map(|&length| Along::all(length)).collect();
    taken.map_or(Ok(()), |taken| write(array, &places, taken, threads))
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
    module.add_function(wrap_pyfunction!(create, module)?)?;
    module.add_function(wrap_pyfunction!(create_array, module)?)?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_again, module)?)
}
