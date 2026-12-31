"""Chunks of different sizes, which zarr-python calls a rectilinear grid."""

import json
import shutil

import numpy as np
import pytest
import torch
import zarr
import zarr.codecs
from zarr.core.common import RunLengthEdges
from zarr.core.metadata.v3 import RectilinearChunkGridMetadata

import torchzarr

rng = np.random.default_rng(11)

GRIDS = [
    ((365,), [[31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]]),
    ((60, 50, 40), [[10, 20, 30], [25, 25], [20, 20]]),
    ((60, 50, 40), [7, [1, 2, 3, 4, 40], [40]]),
    ((60, 50, 40), [[60], 100, [10] * 3 + [5] * 2]),
    # The last chunks reach over the ends.
    ((57, 43), [[10, 20, 40, 5, 5], [30, 30]]),
    ((30, 4, 1, 9), [[3] * 9 + [1, 2], [1, 3], 1, [4, 5]]),
]


@pytest.fixture(autouse=True)
def _enabled():
    with zarr.config.set({"array.rectilinear_chunks": True}):
        yield


def grid(chunks):
    """zarr-python refuses lists that reach over the end of an axis, but not a description with them."""
    return RectilinearChunkGridMetadata(chunk_shapes=chunks)


def numbers(shape, dtype="float32"):
    return rng.integers(0, 200, shape).astype(dtype)


def indices(shape):
    """Some of every kind, for an array of this shape."""
    yield Ellipsis
    yield 0
    yield -1
    yield slice(3, 3)
    yield slice(shape[0] // 3, None, 3)
    yield [shape[0] - 1, 0, shape[0] // 2, 0]
    yield sorted(rng.integers(0, shape[0], 20).tolist())
    if len(shape) > 1:
        yield (slice(None), slice(shape[1] // 2, shape[1]))
        yield (slice(None), rng.integers(0, shape[1], 9).tolist())
        yield (slice(5, 25, 7), -1)
        yield (Ellipsis, slice(None, None, 5))


@pytest.mark.parametrize(("shape", "chunks"), GRIDS)
def test_read(tmp_path, shape, chunks):
    data = numbers(shape)
    theirs = zarr.create_array(tmp_path / "a", data=data, chunks=grid(chunks))
    array = torchzarr.open(tmp_path / "a")
    assert array.chunks == theirs.read_chunk_sizes
    assert array.shards is None
    assert "chunks of at most" in repr(array)
    for index in indices(shape):
        for threads in (1, 4):
            found = array.read(index, threads=threads)
            assert np.array_equal(found.numpy(), data[index]), index


@pytest.mark.parametrize(("shape", "chunks"), GRIDS)
def test_write(tmp_path, shape, chunks):
    data, new = numbers(shape), numbers(shape)
    mine = torchzarr.create_array(tmp_path / "a", data, chunks=chunks, fill_value=3)
    theirs = zarr.create_array(tmp_path / "b", data=data, chunks=grid(chunks), fill_value=3)
    mine_of_theirs = torchzarr.open(tmp_path / "b", mode="r+")
    names = ["a", "b"]
    grids = [json.loads((tmp_path / name / "zarr.json").read_text())["chunk_grid"] for name in names]
    assert grids[0] == grids[1]
    assert mine.chunks == theirs.read_chunk_sizes
    for index in indices(shape):
        data[index] = new[index]
        mine[index] = torch.from_numpy(np.asarray(new[index]))
        mine_of_theirs[index] = torch.from_numpy(np.asarray(new[index]))
        for name in names:
            assert np.array_equal(zarr.open_array(tmp_path / name, mode="r")[...], data), index
        assert np.array_equal(mine[...].numpy(), data)
    files = [sorted(p.relative_to(tmp_path / name) for p in (tmp_path / name).rglob("*")) for name in names]
    assert files[0] == files[1]
    # Chunks with nothing but the value of those that nobody wrote are gone.
    mine[...] = 3
    assert not [path for path in (tmp_path / "a").rglob("*") if path.is_file() and path.name != "zarr.json"]
    assert (mine[...] == 3).all()


@pytest.mark.parametrize("shards", [[[20, 40], [30, 10, 20]], [[20, 20, 20], 60]])
def test_shards(tmp_path, shards):
    data = numbers((60, 60), "int16")
    theirs = zarr.create_array(tmp_path / "a", shape=(60, 60), dtype="int16", chunks=(5, 10), shards=shards)
    theirs[...] = data
    mine = torchzarr.create_array(tmp_path / "b", data, chunks=(5, 10), shards=shards)
    grids = [json.loads((tmp_path / name / "zarr.json").read_text())["chunk_grid"] for name in "ab"]
    assert grids[0] == grids[1]
    for array in (mine, torchzarr.open(tmp_path / "a", mode="r+")):
        assert array.chunks == (5, 10)
        assert array.shards == theirs.write_chunk_sizes
        for index in indices((60, 60)):
            assert np.array_equal(array[index].numpy(), data[index]), index
        array[3:44, 7] = 5
    data[3:44, 7] = 5
    for name in "ab":
        assert np.array_equal(zarr.open_array(tmp_path / name, mode="r")[...], data)


@pytest.mark.parametrize("dtype", ["str", "U7", "datetime64[s]", [("time", "f8"), ("place", "i2")]])
def test_other_values(tmp_path, dtype):
    if dtype == "str":
        data = np.array([f"a{i}" * (i % 4) for i in range(35)], dtype=object).reshape(7, 5)
    elif isinstance(dtype, list):
        data = np.zeros((7, 5), dtype)
        data["time"], data["place"] = rng.random((7, 5)), rng.integers(0, 99, (7, 5))
    else:
        data = rng.integers(0, 10**6, (7, 5)).astype(dtype)
    theirs = zarr.create_array(
        tmp_path / "a", shape=(7, 5), dtype="str" if dtype == "str" else data.dtype, chunks=[[2, 4, 1], [5]]
    )
    theirs[...] = data
    array = torchzarr.open(tmp_path / "a", mode="r+")
    for index in [Ellipsis, 3, slice(1, 6, 2), [6, 0, 3], (slice(None), [4, 1])]:
        if isinstance(dtype, list):
            assert np.array_equal(array["time"][index].numpy(), data["time"][index])
            assert np.array_equal(array["place"][index].numpy(), data["place"][index])
        elif dtype.startswith("datetime"):
            assert np.array_equal(array[index].numpy(), data[index].astype("int64"))
        else:
            assert np.array_equal(np.array(array[index], dtype=object), data[index])
    if dtype == "str":
        array[2:7, 1] = ["one", "", "three", "four", "five"]
        data[2:7, 1] = ["one", "", "three", "four", "five"]
        assert np.array_equal(zarr.open_array(tmp_path / "a", mode="r")[...], data)


def test_crops(tmp_path):
    data = numbers((60, 50))
    zarr.create_array(tmp_path / "a", data=data, chunks=[[10, 20, 30], [7, 3, 40]])
    starts = np.stack([rng.integers(0, 45, 40), rng.integers(0, 35, 40)], 1)
    crops = torchzarr.open(tmp_path / "a").crops(starts, (15, 15))
    assert np.array_equal(crops.numpy(), np.stack([data[y : y + 15, x : x + 15] for y, x in starts]))


def test_another_length(tmp_path):
    """zarr-python adds one chunk for what is new, and leaves the others as they are."""
    data = numbers((30, 20))
    make = {"chunks": [[10, 5, 15], [8, 12]], "fill_value": 7}
    for name in "ab":
        zarr.create_array(tmp_path / name, data=data, **make)
    mine, theirs = torchzarr.open(tmp_path / "a", mode="r+"), zarr.open_array(tmp_path / "b", mode="r+")
    for shape in [(47, 20), (47, 31), (12, 9), (30, 20), (0, 20), (50, 50)]:
        mine.resize(shape)
        theirs.resize(shape)
        grids = [json.loads((tmp_path / name / "zarr.json").read_text())["chunk_grid"] for name in "ab"]
        assert grids[0] == grids[1]
        assert mine.shape == shape
        # What was behind the end before is gone, which zarr-python leaves in the last chunk.
        data = np.pad(
            data[: shape[0], : shape[1]],
            [(0, max(0, n - m)) for n, m in zip(shape, data.shape, strict=True)],
            constant_values=7,
        )
        assert np.array_equal(mine[...].numpy(), data)
        assert np.array_equal(zarr.open_array(tmp_path / "a", mode="r")[...], data)
    mine = torchzarr.create_array(tmp_path / "c", numbers((3, 4)), chunks=[[1, 2], 4])
    mine.append(torch.ones(5, 4))
    mine.append(torch.zeros(5, 4))
    assert mine.chunks == ((1, 2, 5, 5), (4,))
    theirs = zarr.open_array(tmp_path / "c", mode="r")
    assert np.array_equal(theirs[3:], np.repeat([1.0, 0.0], 5)[:, None].repeat(4, 1))


def test_servers_and_zip_files(tmp_path):
    fsspec = pytest.importorskip("fsspec")
    data = numbers((60, 50))
    codecs = {"compressors": zarr.codecs.ZstdCodec()}
    zarr.open_group(tmp_path, mode="w")
    zarr.create_array(tmp_path / "a", data=data, chunks=[[10, 20, 30], [7, 3, 40]], **codecs)
    shards = zarr.create_array(
        tmp_path / "b", shape=(60, 50), dtype="float32", chunks=(5, 5), shards=[[10, 20, 30], [40, 10]], **codecs
    )
    shards[...] = data
    memory = fsspec.filesystem("memory")
    memory.put(str(tmp_path), "/uneven", recursive=True)
    packed = shutil.make_archive(tmp_path.parent / "all", "zip", tmp_path)
    for name in "ab":
        far = torchzarr.open(f"memory://uneven/{name}", mode="r+")
        inside = torchzarr.open(packed)[name]
        for array in (far, inside):
            for index in indices((60, 50)):
                assert np.array_equal(array[index].numpy(), data[index]), index
            starts = np.stack([rng.integers(0, 45, 40), rng.integers(0, 35, 40)], 1)
            crops = array.crops(starts, (15, 15)).numpy()
            assert np.array_equal(crops, np.stack([data[y : y + 15, x : x + 15] for y, x in starts]))
        far[8:33, ::3] = 1
        far.resize((40, 50))
        changed = data[:40].copy()
        changed[8:33, ::3] = 1
        assert np.array_equal(far[...].numpy(), changed)
    memory.rm("/uneven", recursive=True)


def test_many_arrays(tmp_path):
    group = zarr.open_group(tmp_path, mode="w")
    data = {name: numbers((40, 6)) for name in "abc"}
    for (name, values), chunks in zip(data.items(), [[[15, 25], 3], [[1] * 40, 3], (7, 3)], strict=True):
        group.create_array(name, data=values, chunks=chunks)
    found = torchzarr.open(tmp_path).read(["a", "b", "c"], [3, 39, 17])
    for name, values in data.items():
        assert np.array_equal(found[name].numpy(), values[[3, 39, 17]])


def test_long_axes(tmp_path):
    """Nobody makes a list of all chunks."""
    array = zarr.create_array(
        tmp_path / "a", shape=(2**45,), dtype="u1", chunks=grid([RunLengthEdges([(16, 2**40), (8, 2**41)])])
    )
    places = [0, 2**44 - 1, 2**44, 2**45 - 1]
    for i, place in enumerate(places):
        array[place] = i + 1
    mine = torchzarr.open(tmp_path / "a")
    assert mine[places].tolist() == [1, 2, 3, 4]
    assert mine[2**44 - 2 : 2**44 + 2].tolist() == [0, 2, 3, 0]
    with pytest.raises(NotImplementedError, match="more than"):
        _ = mine.chunks


def test_errors(tmp_path):
    data = numbers((10, 10))
    for chunks, text in [
        ([[5, 4], 5], "end at 9"),
        ([[5, 0, 5], 5], "no length of 0"),
        ([[], 5], "end at 0"),
        ([[5, 5]], "2 axes"),
    ]:
        with pytest.raises(ValueError, match=text):
            torchzarr.create_array(tmp_path / "a", data, chunks=chunks)
    with pytest.raises(ValueError, match="only version 3"):
        torchzarr.create_array(tmp_path / "a", data, chunks=[[5, 5], 5], version=2)
    with pytest.raises(ValueError, match="fill every shard"):
        torchzarr.create_array(tmp_path / "a", data, chunks=(2, 5), shards=[[4, 6, 5], 5])
    with pytest.raises(ValueError, match="same shape"):
        torchzarr.create_array(tmp_path / "a", data, chunks=[[5, 5], 5], shards=(10, 10))
    with pytest.raises(ValueError, match="same shape"):
        torchzarr.create_array(tmp_path / "a", data, shards=[[4, 6], 5])
    assert not (tmp_path / "a").exists()


@pytest.mark.parametrize(
    "shapes",
    [
        [[5, 4], 5], [[5, 0, 5], 5], [[], 5], [[5, 5]], [[5, [5, 0]], 5], [[[5, 2, 1]], 5], [0, 5], [-1, 5], ["5", 5],
        [[5, 5], 5, 5], None, 5, [[[2**63, 2**63]], [[2**62, 1]]], [[[2**63, 2**63], 2**64 - 1], 5],
    ],
)  # fmt: skip
def test_damaged(tmp_path, shapes):
    zarr.create_array(tmp_path / "a", data=numbers((10, 10)), chunks=[[5, 5], 5])
    path = tmp_path / "a" / "zarr.json"
    about = json.loads(path.read_text())
    about["chunk_grid"]["configuration"]["chunk_shapes"] = shapes
    path.write_text(json.dumps(about))
    with pytest.raises((ValueError, OSError)):
        torchzarr.open(tmp_path / "a")[...]
    about["chunk_grid"]["configuration"] = {"kind": "elsewhere"}
    path.write_text(json.dumps(about))
    with pytest.raises(NotImplementedError, match="elsewhere"):
        torchzarr.open(tmp_path / "a")
