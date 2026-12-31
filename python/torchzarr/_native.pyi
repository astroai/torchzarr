import pathlib
from collections.abc import Iterator, Sequence
from types import EllipsisType
from typing import Any, Literal, SupportsIndex

# A path, an address such as `s3://bucket/name`, or an object of fsspec or universal_pathlib that names a place there. Also
# any store, group or array of zarr-python, such as a session of Icechunk.
# A zip file can also be an open file, or bytes.
Source = str | pathlib.Path | Any
Library = Literal["torch", "jax", "numpy"] | None
Pick = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Index = Pick | tuple[Pick, ...]
# One shape for all, or a list for some axes with the length of every part.
Parts = int | Sequence[int | None | Sequence[int]]

class Array:
    """Numbers that belong to no library. PyTorch, JAX and NumPy can take them over without a copy."""

    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> str: ...
    @property
    def nbytes(self) -> int: ...
    @property
    def address(self) -> int: ...
    def __dlpack__(self, **options: Any) -> Any: ...
    def __dlpack_device__(self) -> tuple[int, int]: ...

class Dataset:
    """An array in a store. An index such as `array[100:200, 50]` reads that part of it."""

    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def ndim(self) -> int: ...
    @property
    def dtype(self) -> str:
        """The name of the type of the numbers, or "str", "bytes" or "record"."""
    @property
    def fields(self) -> list[str]:
        """The names of the fields of records, each of which is a `Dataset` of its own, as in `array["name"]`."""
    @property
    def value_shape(self) -> tuple[int, ...]:
        """The shape of a single value. Only raw bytes and arrays in records have axes, which follow those of the array."""
    @property
    def time_type(self) -> str | None:
        """What the numbers are if they stand for times, such as "datetime64[ns]", which is int64 in a tensor."""
    @property
    def chunks(self) -> tuple[int, ...] | tuple[tuple[int, ...], ...]:
        """The shape of the parts that are compressed on their own.

        If they do not all have the same, there is a tuple for each axis, with the length of every chunk.
        """
    @property
    def shards(self) -> tuple[int, ...] | tuple[tuple[int, ...], ...] | None:
        """The shape of what one file has, if it has several chunks. If they do not all have the same, as for `chunks`."""
    @property
    def dimensions(self) -> list[str]:
        """The names of the axes, if the file has them."""
    @property
    def attributes(self) -> dict[str, Any]:
        """What somebody says about the array. Set it to replace all of them, with an array that is open for changes."""
    @attributes.setter
    def attributes(self, attributes: dict[str, Any]) -> None: ...
    def update_attributes(self, attributes: dict[str, Any]) -> None:
        """Add attributes, or replace those that have the same names."""
    @property
    def snapshot(self) -> str | None:
        """The name of the version that this is, if the store has several, as those of Icechunk do."""
    @property
    def fill_value(self) -> Any:
        """The value where nobody wrote anything, which often stands for "no value" as well. It is not applied."""
    def read(
        self,
        index: Index | None = None,
        *,
        out: Any = None,
        library: Library = None,
        device: Any = None,
        threads: int | None = None,
    ) -> Any:
        """Read a part, or all without an index, with other choices than those of `open`.

        `out` is a tensor for the result, in the memory of the CPU. `device` is one of PyTorch or JAX, or its name.
        Text comes as lists, and records as a dict with a tensor for each field.
        """
    def crops(
        self,
        starts: Any,
        size: Sequence[int],
        *,
        out: Any = None,
        library: Library = None,
        device: Any = None,
        threads: int | None = None,
    ) -> Any:
        """Many boxes of the same size as one tensor with a new first axis. `starts` has a row for each."""
    def write(self, index: Index, values: Any, *, threads: int | None = None) -> None:
        """What `array[index] = values` does, with at most so many threads."""
    def append(self, values: Any, axis: int = 0, *, threads: int | None = None) -> None:
        """Make the array longer along an axis, and write these values there. Others who append wait for each other."""
    def resize(self, shape: int | Sequence[int]) -> None:
        """Give the array another shape with as many axes. What is not inside of it any more is gone."""
    def __getitem__(self, key: Index) -> Any: ...
    def __setitem__(self, key: Index, values: Any) -> None:
        """Write a tensor of the shape and the type of this part, or a single number for all of it."""
    def __len__(self) -> int: ...

class Group:
    """A group of Zarr: arrays, other groups and attributes."""

    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def attributes(self) -> dict[str, Any]: ...
    @attributes.setter
    def attributes(self, attributes: dict[str, Any]) -> None: ...
    def update_attributes(self, attributes: dict[str, Any]) -> None:
        """Add attributes, or replace those that have the same names."""
    @property
    def snapshot(self) -> str | None:
        """The name of the version that this is, if the store has several, as those of Icechunk do."""
    @property
    def arrays(self) -> list[str]:
        """The names of the arrays in this group."""
    @property
    def groups(self) -> list[str]:
        """The names of the groups in this one."""
    def keys(self) -> list[str]: ...
    def read(
        self,
        names: Sequence[str],
        index: Index | None = None,
        *,
        library: Library = None,
        device: Any = None,
        threads: int | None = None,
    ) -> dict[str, Any]:
        """The same part of several arrays at once."""
    def create_group(self, name: str, *, attributes: dict[str, Any] | None = None, overwrite: bool = False) -> Group:
        """Make a new group in this one, and those in front of the last part of the name as well."""
    def create_array(
        self,
        name: str,
        data: Any = None,
        *,
        shape: int | Sequence[int] | None = None,
        dtype: Any = None,
        chunks: Parts | None = None,
        shards: Parts | None = None,
        codecs: Any = None,
        fill_value: Any = None,
        order: Literal["C", "F"] = "C",
        separator: Literal["/", "."] | None = None,
        dimensions: Sequence[str | None] | None = None,
        attributes: dict[str, Any] | None = None,
        overwrite: bool = False,
        threads: int | None = None,
    ) -> Dataset:
        """Make a new array in this group, from a tensor or anything else with numbers or text, or from a `shape` and a `dtype`.

        Args:
            data: the values, or None for an array that has none yet. A dict with a tensor for each field makes records.
            dtype: a name such as "float32", "datetime64[ns]", "str" or "bytes", or a type of PyTorch or NumPy.
            chunks: the shape of the parts that are compressed on their own, or a single number for all axes. A list for an
                axis has the length of every chunk.
            shards: the shape of what one file has, if that is several chunks, or lists in the same way.
            codecs: what happens to every chunk, one after the other: names such as "blosc", dicts as in the files, or codecs
                of zarr-python and numcodecs. It is "zstd" if nobody says anything, and nothing for an empty list.
            fill_value: what the places have where nobody has written anything.
            order: "C", or "F" for chunks whose first axis is the quickest.
            separator: "/" or ".", which stands between the numbers in the names of the files.
            dimensions: the names of the axes.
            overwrite: whether to remove whatever has this name.
        """
    def consolidate(self) -> None:
        """Write the descriptions of all that is in this group into its own one, so that readers have to ask only once."""
    def __getitem__(self, path: str) -> Any: ...
    def __delitem__(self, path: str) -> None:
        """Remove an array or a group with all that is in it."""
    def __contains__(self, path: str) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...

def open(
    source: Source,
    library: Library = "torch",
    device: Any = None,
    mode: Literal["r", "r+"] = "r",
    *,
    branch: str | None = None,
    tag: str | None = None,
    snapshot: str | None = None,
    elsewhere: Any = None,
) -> Any:
    """A `Group`, or a `Dataset` if there is an array. With the mode "r+", it can also be changed.

    Zip files and stores of Icechunk only change through zarr-python and the library icechunk, as the guide says.

    A store of Icechunk has several versions. This opens the newest one of the branch "main", or the one with one of these
    names. Its chunks can be in files that are not in the store, and nobody reads those unless `elsewhere` says that it may:
    with the beginning of their addresses such as "s3://bucket/files/", or a list of them. In a dict, each of these has the
    options of fsspec for it, or another source that has copies of the files.
    """

def create(
    path: Source,
    library: Library = "torch",
    device: Any = None,
    *,
    attributes: dict[str, Any] | None = None,
    version: Literal[2, 3] = 3,
    overwrite: bool = False,
) -> Group:
    """Make a new group. With `overwrite`, a group or an array that is there is removed first."""

def create_array(
    path: Source,
    data: Any = None,
    *,
    shape: int | Sequence[int] | None = None,
    dtype: Any = None,
    chunks: Parts | None = None,
    shards: Parts | None = None,
    codecs: Any = None,
    fill_value: Any = None,
    order: Literal["C", "F"] = "C",
    separator: Literal["/", "."] | None = None,
    dimensions: Sequence[str | None] | None = None,
    attributes: dict[str, Any] | None = None,
    version: Literal[2, 3] = 3,
    overwrite: bool = False,
    threads: int | None = None,
) -> Dataset:
    """Make a new array that is in no group, and otherwise as `Group.create_array` does."""

def keep_unpacked(bytes: int) -> None:
    """Unpacked chunks that somebody has wanted twice stay in memory, up to so many bytes. Without this, it is 256 MB."""
