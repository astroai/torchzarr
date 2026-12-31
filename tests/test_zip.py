"""Stores in zip files."""

import io
import pathlib
import pickle
import struct
import zipfile

import numpy as np
import pytest
import torch
import zarr

import torchzarr
from test_far import Server, in_time

pytestmark = pytest.mark.filterwarnings("ignore")
rng = np.random.default_rng(6)

WAYS = [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2]


@pytest.fixture
def server(tmp_path):
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


def make(path, version=3, way=zipfile.ZIP_STORED):
    """A store that zarr-python writes, and the values of its arrays."""
    values = {"x": rng.normal(size=(40, 30)).astype("f4"), "deep/down/y": np.arange(7), "n": np.array(["a", "bcd"])}
    store = zarr.storage.ZipStore(path, mode="w", compression=way)
    group = zarr.create_group(store, zarr_format=version, attributes={"title": "t"})
    group.create_array("x", data=values["x"], chunks=(4, 5), dimension_names=["a", "b"] if version == 3 else None)
    group.create_array("deep/down/y", data=values["deep/down/y"], chunks=3, attributes={"units": "m"})
    group.create_array("n", data=values["n"])
    if version == 3:
        values["s"] = rng.integers(0, 9, (64, 64))
        group.create_array("s", data=values["s"], chunks=(8, 8), shards=(32, 32))
    store.close()
    return values


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("way", WAYS)
def test_same_as_zarr(tmp_path, server, version, way):
    values = make(tmp_path / "a.zip", version, way)
    with open(tmp_path / "a.zip", "rb") as file:
        for source in [
            tmp_path / "a.zip",
            str(tmp_path / "a.zip"),
            server / "a.zip",
            zarr.storage.ZipStore(tmp_path / "a.zip", mode="r"),
            (tmp_path / "a.zip").read_bytes(),
            file,
        ]:
            group = torchzarr.open(source)
            assert group.attributes == {"title": "t"}
            assert group.keys() == sorted({name.split("/")[0] for name in values})
            assert group["deep/down/y"].attributes == {"units": "m"}
            assert "nothing" not in group
            for name, expected in values.items():
                np.testing.assert_array_equal(group[name][:], expected)
            np.testing.assert_array_equal(group["x"][3:9, [1, 28]], values["x"][3:9, [1, 28]])
            crops = group["x"].crops([[0, 1], [30, 20]], (10, 10))
            np.testing.assert_array_equal(crops[1], values["x"][30:40, 20:30])
    again = pickle.loads(pickle.dumps(torchzarr.open(tmp_path / "a.zip")["x"]))
    np.testing.assert_array_equal(again[:], values["x"])
    assert str(again.path) == str(tmp_path / "a.zip/x")


def test_files_that_were_written_twice(tmp_path):
    """The last one counts, as for zarr-python."""
    store = zarr.storage.ZipStore(tmp_path / "a.zip", mode="w")
    array = zarr.create_array(store, data=np.arange(10), chunks=5)
    array[2:4] = 0
    array.attrs["a"] = 1
    store.close()
    found = torchzarr.open(tmp_path / "a.zip")
    assert found[:].tolist() == [0, 1, 0, 0, 4, 5, 6, 7, 8, 9]
    assert found.attributes == {"a": 1}


def test_large_files_and_strange_ones(tmp_path):
    torchzarr.create_array(tmp_path / "a", torch.arange(100), chunks=10, codecs=[])
    files = [file for file in (tmp_path / "a").rglob("*") if file.is_file()]
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as made:
        made.comment = b"a remark" * 1000
        for file in files:
            # The head gets numbers of 64 bits, as for files with more than 4 GB, and the list does not.
            with made.open(str(file.relative_to(tmp_path / "a")), "w", force_zip64=True) as out:
                out.write(file.read_bytes())
    assert torch.equal(torchzarr.open(tmp_path / "a.zip")[:], torch.arange(100))
    # With something in front, such as a program that unpacks it.
    before = b"#!/bin/sh\n" * 50
    (tmp_path / "b.zip").write_bytes(before + (tmp_path / "a.zip").read_bytes())
    assert zipfile.ZipFile(tmp_path / "b.zip").testzip() is None
    assert torch.equal(torchzarr.open(tmp_path / "b.zip")[:], torch.arange(100))


def test_numbers_of_64_bits(tmp_path, monkeypatch):
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 50)
    monkeypatch.setattr(zipfile, "ZIP_FILECOUNT_LIMIT", 3)
    values = make(tmp_path / "a.zip")
    assert b"PK\6\6" in (tmp_path / "a.zip").read_bytes()
    np.testing.assert_array_equal(torchzarr.open(tmp_path / "a.zip")["x"][:], values["x"])
    (tmp_path / "b.zip").write_bytes(b"front" + (tmp_path / "a.zip").read_bytes())
    np.testing.assert_array_equal(torchzarr.open(tmp_path / "b.zip")["s"][:], values["s"])


def test_few_round_trips(tmp_path, server):
    make(tmp_path / "a.zip")
    server.delay = 0.1
    in_time(server, 10, lambda: torchzarr.open(server / "a.zip")["x"][:])
    # The heads, the tables and the chunks of four shards.
    in_time(server, 14, lambda: torchzarr.open(server / "a.zip")["s"][:])


def test_nobody_writes_there(tmp_path):
    make(tmp_path / "a.zip")
    before = (tmp_path / "a.zip").read_bytes()
    group = torchzarr.open(tmp_path / "a.zip", mode="r+")
    for change in [
        lambda: group["x"].__setitem__(0, 1),
        lambda: group["x"].append(np.ones((1, 30), "f4")),
        lambda: group.create_array("z", [1]),
        lambda: torchzarr.create(tmp_path / "a.zip", overwrite=True),
        lambda: torchzarr.create_array(tmp_path / "a.zip", [1]),
    ]:
        with pytest.raises(NotImplementedError, match="nobody can|this version makes folders"):
            change()
    assert (tmp_path / "a.zip").read_bytes() == before


def read_all(source):
    group = torchzarr.open(source, "numpy")
    return {name: group[name][:] for name in ["x", "deep/down/y", "n", "s"]}


def test_damaged_files(tmp_path):
    """There is an error, or the values are right. A file with another name in the list is a chunk that nobody wrote."""
    values = make(tmp_path / "a.zip", way=zipfile.ZIP_DEFLATED)
    whole = (tmp_path / "a.zip").read_bytes()
    wrong = 0
    for i in range(600):
        damaged = bytearray(whole)
        if i % 3 == 0:
            damaged = damaged[: rng.integers(0, len(damaged))]
        else:
            # Most of it is in the list at the end.
            first = len(whole) - 6000 if i % 3 == 1 else 0
            for at in rng.integers(first, len(damaged), 3):
                damaged[at] = rng.integers(0, 256)
        try:
            found = read_all(bytes(damaged))
        except (OSError, KeyError, ValueError, NotImplementedError, MemoryError):
            wrong += 1
            continue
        for name, expected in values.items():
            missing = "" if name == "n" else 0
            assert np.all((np.asarray(found[name]) == expected) | (np.asarray(found[name]) == missing))
    assert wrong > 300


@pytest.mark.parametrize("name", ["x", "s"])
def test_a_wrong_name_in_the_list(tmp_path, server, name):
    """The chunk of one place never stands for that of another one."""
    make(tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as file:
        first, last = [each for each in file.namelist() if each in (f"{name}/c/0/0", f"{name}/c/0/1")]
    # The list is at the end, and the last file with a name counts.
    before, _, after = (tmp_path / "a.zip").read_bytes().rpartition(last.encode())
    (tmp_path / "a.zip").write_bytes(before + first.encode() + after)
    place = (0, 0) if first.endswith("0") else (0, -1 if name == "s" else 5)
    for source in [tmp_path / "a.zip", server / "a.zip"]:
        array = torchzarr.open(source)[name]
        for wanted in [slice(None), place]:
            with pytest.raises(OSError, match=f"{first}: .* has another name there"):
                array[wanted]


@pytest.mark.parametrize("size", [0, 5, 21, 22, 40, 70000])
def test_no_zip_files(tmp_path, size):
    (tmp_path / "a.zip").write_bytes(b"P" * size)
    with pytest.raises(OSError, match="this is no zip file"):
        torchzarr.open(tmp_path / "a.zip")


def test_a_list_that_lies():
    made = io.BytesIO()
    with zipfile.ZipFile(made, "w") as file:
        file.writestr("zarr.json", "{}")
    for at, number in [(12, 2**32 - 1), (16, 2**32 - 1), (12, 0)]:
        end = len(made.getvalue()) - 22
        damaged = bytearray(made.getvalue())
        damaged[end + at : end + at + 4] = struct.pack("<I", number)
        with pytest.raises(OSError):
            torchzarr.open(bytes(damaged))


def test_folders_with_names_that_are_alike(tmp_path):
    group = torchzarr.create(tmp_path / "a")
    for name in ["a", "a-b", "a.b", "ab", "a0", "z/a", "z/a!/c"]:
        group.create_array(name, [1])
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as made:
        for file in sorted((tmp_path / "a").rglob("*")):
            made.write(file, file.relative_to(tmp_path / "a"))
    found = torchzarr.open(pathlib.Path(tmp_path / "a.zip"))
    assert found.keys() == group.keys()
    assert found["z"].keys() == ["a", "a!"]
