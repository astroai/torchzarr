"""Stores, groups and arrays of zarr-python that are open already."""

import multiprocessing
import pickle

import numpy as np
import pytest
import torch
import zarr
from zarr.storage import FsspecStore, LocalStore, LoggingStore, MemoryStore, StorePath, WrapperStore, ZipStore

import torchzarr

pytest.importorskip("fsspec")
pytestmark = pytest.mark.filterwarnings("ignore")
rng = np.random.default_rng(9)


def make(store, version=3):
    group = zarr.create_group(store, zarr_format=version, attributes={"title": "t"})
    values = {"x": rng.normal(size=(40, 30)).astype("f4"), "deep/down/y": np.arange(7), "n": np.array(["a", "bcd"])}
    group.create_array("x", data=values["x"], chunks=(4, 5))
    group.create_array("deep/down/y", data=values["deep/down/y"], chunks=3)
    group.create_array("n", data=values["n"])
    if version == 3:
        values["s"] = rng.integers(0, 9, (64, 64))
        group.create_array("s", data=values["s"], chunks=(8, 8), shards=(32, 32))
    return values


def session(tmp_path):
    icechunk = pytest.importorskip("icechunk")
    icechunk.set_logs_filter("error")
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(tmp_path / "ice")))
    return repo, repo.writable_session("main")


STORES = {
    "memory": lambda path: MemoryStore(),
    "wrapper": lambda path: WrapperStore(LocalStore(path)),
    "logging": lambda path: LoggingStore(MemoryStore(), log_level="ERROR"),
    "local": lambda path: LocalStore(path),
    "fsspec": lambda path: FsspecStore.from_url(f"memory://{path.name}"),
    "session": lambda path: session(path)[1].store,
}


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("name", STORES)
def test_all_kinds(tmp_path, name, version):
    if (name, version) == ("session", 2):
        pytest.skip("Icechunk has no arrays of version 2")
    store = STORES[name](tmp_path)
    values = make(store, version)
    group = torchzarr.open(store)
    assert group.attributes == {"title": "t"} and group.keys() == sorted({name.split("/")[0] for name in values})
    for name, expected in values.items():
        np.testing.assert_array_equal(group[name][:], expected)
    np.testing.assert_array_equal(group["x"][3:9, [1, 28]], values["x"][3:9, [1, 28]])
    theirs = zarr.open_group(store, mode="r")
    for source in [theirs["x"], StorePath(store, "x"), theirs.store_path / "x"]:
        np.testing.assert_array_equal(torchzarr.open(source)[5:20], values["x"][5:20])
    for source in [theirs["deep"], StorePath(store, "deep")]:
        assert torchzarr.open(source)["down"].arrays == ["y"]
    for source in [StorePath(store, "nothing"), MemoryStore()]:
        with pytest.raises(FileNotFoundError, match="there is no group or array of Zarr"):
            torchzarr.open(source)


def test_zip(tmp_path):
    store = ZipStore(tmp_path / "a.zip", mode="w")
    values = make(store)
    store.close()
    store = ZipStore(tmp_path / "a.zip", mode="r")
    np.testing.assert_array_equal(torchzarr.open(store)["x"][:], values["x"])
    np.testing.assert_array_equal(torchzarr.open(StorePath(store, "deep/down/y"))[:], values["deep/down/y"])


@pytest.mark.filterwarnings("ignore:Duplicate name")
def test_writing_zip(tmp_path):
    """Python makes the file. It can have a chunk twice, and then the last one counts."""
    with ZipStore(tmp_path / "a.zip", mode="w") as store:
        group = torchzarr.create(store, attributes={"a": 1})
        group.create_array("deep/x", np.arange(40).reshape(8, 5), chunks=(3, 2))
        array = torchzarr.open(StorePath(store, "deep/x"), mode="r+")
        array[2:4] = -1
        array.append(np.ones((2, 5), int))
    expected = np.concatenate([np.arange(40).reshape(8, 5), np.ones((2, 5), int)])
    expected[2:4] = -1
    with ZipStore(tmp_path / "a.zip", mode="r") as store:
        theirs = zarr.open_group(store, mode="r")
        assert dict(theirs.attrs) == {"a": 1}
        np.testing.assert_array_equal(theirs["deep/x"][:], expected)
    np.testing.assert_array_equal(torchzarr.open(tmp_path / "a.zip")["deep/x"][:], expected)
    with ZipStore(tmp_path / "a.zip", mode="a") as store:
        torchzarr.open(store, mode="r+").create_array("y", np.arange(3))
    assert torchzarr.open(tmp_path / "a.zip")["y"][:].tolist() == [0, 1, 2]


@pytest.mark.parametrize("name", STORES)
def test_writing(tmp_path, name):
    store = STORES[name](tmp_path)
    group = torchzarr.create(store, attributes={"a": 1})
    values = torch.arange(2000).view(50, 40)
    array = group.create_array("deep/x", values, chunks=(7, 9), attributes={"units": "m"})
    array[3:20, 5] = -1
    values[3:20, 5] = -1
    array.append(values[:5])
    group.create_array("s", values, chunks=(5, 5), shards=(20, 20))[10] = 0
    group.create_array("gone", [1])
    del group["gone"]
    group.update_attributes({"b": 2})
    theirs = zarr.open_group(store, mode="r")
    assert dict(theirs.attrs) == {"a": 1, "b": 2} and dict(theirs["deep/x"].attrs) == {"units": "m"}
    np.testing.assert_array_equal(theirs["deep/x"][:], torch.cat([values, values[:5]]))
    values[10] = 0
    np.testing.assert_array_equal(theirs["s"][:], values)
    assert sorted(theirs.keys()) == ["deep", "s"]
    again = torchzarr.open(store, mode="r+")["deep/x"]
    again.resize((8, 40))
    again[:] = 5
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["deep/x"][:], np.full((8, 40), 5))
    single = torchzarr.create_array(StorePath(store, "alone"), values)
    assert torch.equal(single[:], values)
    np.testing.assert_array_equal(zarr.open_group(store, mode="r")["alone"][:], values)


def test_a_commit(tmp_path):
    """icechunk keeps the versions, and torchzarr writes the values."""
    repo, writing = session(tmp_path)
    group = torchzarr.create(writing.store)
    group.create_array("x", torch.arange(100), chunks=10)
    first = writing.commit("first")
    writing = repo.writable_session("main")
    array = torchzarr.open(writing.store, mode="r+")["x"]
    array[15:35] = 0
    array.append(torch.ones(20, dtype=torch.int64))
    # Nobody else sees it before the commit.
    assert torch.equal(torchzarr.open(tmp_path / "ice")["x"][:], torch.arange(100))
    second = writing.commit("second")
    expected = torch.cat([torch.arange(100), torch.ones(20, dtype=torch.int64)])
    expected[15:35] = 0
    assert torch.equal(torchzarr.open(tmp_path / "ice")["x"][:], expected)
    assert torch.equal(torchzarr.open(tmp_path / "ice", snapshot=first)["x"][:], torch.arange(100))
    assert torchzarr.open(tmp_path / "ice").snapshot == second


def test_a_store_that_is_only_read(tmp_path):
    repo, writing = session(tmp_path)
    make(writing.store)
    writing.commit("x")
    group = torchzarr.open(repo.readonly_session("main").store, mode="r+")
    with pytest.raises(OSError):
        group["x"][0] = 1


def look(array, queue):
    queue.put(array[5:8].tolist())


@pytest.mark.parametrize("name", ["memory", "wrapper", "session"])
def test_other_processes(tmp_path, name):
    store = STORES[name](tmp_path)
    values = make(store)
    array = torchzarr.open(store, "numpy")["x"]
    array[:3]
    if name == "wrapper":
        assert pickle.loads(pickle.dumps(array))[5:8].tolist() == values["x"][5:8].tolist()
    if name == "session" or "fork" not in multiprocessing.get_all_start_methods():
        return
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=look, args=(array, queue))
    child.start()
    assert queue.get(timeout=60) == values["x"][5:8].tolist()
    child.join()
