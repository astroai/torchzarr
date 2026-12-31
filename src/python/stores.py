"""Stores of zarr-python that only have functions of Python, such as those in memory or a session of Icechunk."""

from fsspec.asyn import AsyncFileSystem
from zarr.abc.store import RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype


class Keys(AsyncFileSystem):
    """Such a store as a file system, because that is what everything else here knows."""

    protocol = "zarr"
    cachable = False

    def __init__(self, store, **options):
        super().__init__(**options)
        self.store = store

    def unstrip_protocol(self, name):
        # Some describe themselves with several lines.
        store = str(self.store)
        return (store if "://" in store and "\n" not in store else f"<{type(self.store).__name__}>") + name

    async def _cat_file(self, path, start=None, end=None, **options):
        if start is None and end is None:
            part = None
        elif end is None:
            part = SuffixByteRequest(-start)
        else:
            part = RangeByteRequest(start or 0, end)
        found = await self.store.get(path.lstrip("/"), default_buffer_prototype(), part)
        if found is None:
            raise FileNotFoundError(path)
        return found.to_bytes()

    async def _ls(self, path, detail=True, **options):
        names = [name.rstrip("/") async for name in self.store.list_dir(path.strip("/"))]
        # They do not say what is a folder. In a group, everything is one that has no name of Zarr.
        kinds = {name: "file" if name.startswith(".z") or name == "zarr.json" else "directory" for name in names}
        return [{"name": f"{path.rstrip('/')}/{name}", "type": kind} for name, kind in kinds.items()]

    async def _info(self, path, **options):
        return {"name": path, "type": "file", "size": await self.store.getsize(path.lstrip("/"))}

    async def _pipe_file(self, path, value, **options):
        await self.store.set(path.lstrip("/"), default_buffer_prototype().buffer.from_bytes(value))

    async def _rm_file(self, path, **options):
        await self.store.delete(path.lstrip("/"))


class Session(Keys):
    """A session of Icechunk. It fails where others say that there is no such file, or that a file has fewer bytes."""

    async def _cat_file(self, path, start=None, end=None, **options):
        key = path.lstrip("/")
        if not is_known(key) or start == 0 and not await self.store.exists(key):
            raise FileNotFoundError(path)
        end = min(end, await self.store.getsize(key)) if start == 0 else end
        return await super()._cat_file(path, start, end)

    async def _rm_file(self, path, **options):
        if is_known(path):
            await super()._rm_file(path)


def is_known(key):
    """Whether Icechunk has such names: descriptions of version 3, and chunks."""
    *folders, name = key.split("/")
    return name in ("zarr.json", "c") or "c" in folders and name.isdecimal()


class Place:
    """A folder in a file system."""

    def __init__(self, system, path):
        self.fs, self.path = system, path


def find(source):
    """What to open for something of zarr-python: a store, a place in one, or a group or an array."""
    source = getattr(source, "store_path", source)
    store, path = (source.store, source.path) if hasattr(source, "store") else (source, "")
    if type(store).__name__ == "LocalStore":
        return store.root / path
    if hasattr(store, "fs"):
        return Place(store.fs, "/".join(part for part in (store.path.rstrip("/"), path) if part) or "/")
    kind = Session if type(store).__name__ == "IcechunkStore" else Keys
    return Place(kind(store), "/" + path)
