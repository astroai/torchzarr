import pathlib
from collections.abc import Iterator, Sequence
from types import EllipsisType
from typing import Any, Literal, SupportsIndex

# A path, an address such as `s3://bucket/name`, or an object of fsspec, Zarr or universal_pathlib that names a place there.
Source = str | pathlib.Path | Any
Library = Literal["torch", "jax", "numpy"] | None
Pick = SupportsIndex | slice | EllipsisType | Sequence[int] | Sequence[bool] | Any
Index = Pick | tuple[Pick, ...]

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
    def chunks(self) -> tuple[int, ...]:
        """The shape of the parts that are compressed on their own."""
    @property
    def shards(self) -> tuple[int, ...] | None:
        """The shape of what one file has, if it has several chunks."""
    @property
    def dimensions(self) -> list[str]:
        """The names of the axes, if the file has them."""
    @property
    def attributes(self) -> dict[str, Any]: ...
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
    def __getitem__(self, key: Index) -> Any: ...
    def __len__(self) -> int: ...

class Group:
    """A group of Zarr: arrays, other groups and attributes."""

    @property
    def path(self) -> pathlib.Path | str: ...
    @property
    def attributes(self) -> dict[str, Any]: ...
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
    def __getitem__(self, path: str) -> Any: ...
    def __contains__(self, path: str) -> bool: ...
    def __iter__(self) -> Iterator[str]: ...

def open(source: Source, library: Library = "torch", device: Any = None) -> Any:
    """A `Group`, or a `Dataset` if there is an array."""

def keep_unpacked(bytes: int) -> None: ...
