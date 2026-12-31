"""What one can ask for: indices, crops, several arrays, times, other processes."""

import multiprocessing
import pickle
import time

import numcodecs
import numpy as np
import pytest
import torch
import zarr

import torchzarr

rng = np.random.default_rng(3)
CODECS = {
    "nothing": None,
    "blosc": zarr.codecs.BloscCodec(cname="lz4", shuffle="shuffle"),
    "zstd": zarr.codecs.ZstdCodec(level=1),
}


@pytest.fixture
def store(tmp_path):
    """A small forecast: two arrays with the same axes, and one with others."""
    group = zarr.open_group(tmp_path / "a.zarr", mode="w", attributes={"model": "none"})
    options = {"chunks": (4, 5, 6, 7), "dimension_names": ["time", "level", "y", "x"], "fill_value": -999}
    temperature = rng.integers(-300, 300, (12, 7, 20, 30)).astype("i2")
    group.create_array("temperature", data=temperature, attributes={"scale_factor": 0.1}, **options)
    group.create_array("surface/wind", data=rng.normal(size=(12, 7, 20, 30)).astype("f4"), chunks=(1, 7, 20, 30))
    group.create_array("height", data=rng.normal(size=(20, 30)), chunks=(20, 30))
    return tmp_path / "a.zarr"


def random_index(shape):
    """An index with at most one list, which means the same to NumPy and to us."""
    key, listed, has_numbers = [], rng.integers(-1, len(shape)), rng.random() < 0.5
    for axis, length in enumerate(shape):
        start, stop = sorted(int(i) for i in rng.integers(0, length + 1, 2))
        if axis == listed:
            places = rng.integers(-length, length, rng.integers(0, 6))
            mask = rng.random(length) < 0.4
            key.append([places.tolist(), places, torch.from_numpy(places), mask, mask.tolist()][rng.integers(5)])
        elif has_numbers and (axis < listed or listed < 0 and rng.random() < 0.5):
            key.append(int(rng.integers(-length, length)))
        else:
            key.append(slice(start, stop, int(rng.integers(1, 4))))
    if rng.random() < 0.3:
        key = [*key[:-1], ...] if rng.random() < 0.5 else [..., *key[1:]]
    return tuple(key)


@pytest.mark.parametrize("codec", CODECS)
def test_random_indices(tmp_path, codec):
    values = rng.integers(0, 1000, (11, 9, 13, 8)).astype("i4")
    zarr.create_array(tmp_path / "a", data=values, chunks=(3, 4, 13, 2), compressors=CODECS[codec])
    array = torchzarr.open(tmp_path / "a")
    for _ in range(300):
        key = random_index(values.shape)
        plain = tuple(k.numpy() if isinstance(k, torch.Tensor) else k for k in key)
        # An empty list has no type.
        plain = tuple(np.array(k, int) if isinstance(k, list) and not k else k for k in plain)
        np.testing.assert_array_equal(array[key], values[plain], err_msg=str(key))


def test_indices_that_mean_different_things(store):
    array = torchzarr.open(store)["temperature"]
    for key in [(0, slice(None), [1, 2]), (slice(None), [1, 2], slice(None), 0)]:
        with pytest.raises(IndexError, match="between the list and a number"):
            array[key]
    assert array[[1, 2], :, 0].shape == (2, 7, 30)
    with pytest.raises(IndexError, match="one list"):
        array[[1], [2]]
    for key in [None, True, "a", 1.5, torch.tensor(True)]:
        with pytest.raises((TypeError, KeyError)):
            array[key]
    for key in [12, -13, [0, 12], (0, 0, 0, 0, 0), (..., ...), [True, False]]:
        with pytest.raises(IndexError):
            array[key]
    with pytest.raises(ValueError, match="backwards"):
        array[::-1]


@pytest.mark.parametrize("shards", [None, (8, 40, 60)])
@pytest.mark.parametrize("codec", CODECS)
def test_crops(tmp_path, codec, shards):
    values = rng.normal(size=(9, 100, 130)).astype("f4")
    zarr.create_array(tmp_path / "a", data=values, chunks=(4, 20, 30), shards=shards, compressors=CODECS[codec])
    array = torchzarr.open(tmp_path / "a")
    for count in (0, 1, 3, 200):
        starts = np.stack([rng.integers(0, n, count) for n in (9, 100 - 24, 130 - 32)], 1)
        wanted = np.array([values[t, y : y + 24, x : x + 32] for t, y, x in starts]).reshape(count, 24, 32)
        for some in (starts, torch.from_numpy(starts), starts.tolist())[: 3 if count else 2]:
            for threads in (1, 3, None):
                found = array.crops(some, (24, 32), threads=threads)
                assert found.shape == (count, 24, 32)
                np.testing.assert_array_equal(found, wanted)
    # Boxes along the first axis only, and all of the others.
    np.testing.assert_array_equal(array.crops([0, 5], (3,)), np.stack([values[0:3], values[5:8]]))
    out = torch.zeros(2, 3, 100, 130)
    assert array.crops([0, 5], (3,), out=out) is out
    assert torch.equal(out[1], torch.from_numpy(values[5:8]))
    for starts in ([[0, 90, 0]], [[0, -1, 0]], [[9, 0, 0]]):
        with pytest.raises(IndexError):
            array.crops(starts, (24, 32))
    for starts, size in [([[0, 1], [2]], (3,)), ([[0, 0, 0, 0]], (1,)), ([[0]], (1, 2))]:
        with pytest.raises(ValueError):
            array.crops(starts, size)


@pytest.mark.parametrize("kept", [0, 1 << 28])
@pytest.mark.parametrize("dtype", [">f4", "?", "<c16", "<f2", "<M8[s]"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_crops_that_share_chunks(tmp_path, dtype, order, kept):
    """Many boxes from a few chunks, some of which nobody has written."""
    values = np.zeros((90, 80), dtype)
    values[:50, :45] = rng.integers(0, 256, (50, 45)).astype(dtype)
    filters = None if dtype == "?" else [numcodecs.Shuffle(values.itemsize)]
    options = {"zarr_format": 2, "chunks": (25, 15), "filters": filters, "order": order, "fill_value": 0}
    options |= {"config": {"write_empty_chunks": False}, "compressors": numcodecs.GZip(1)}
    zarr.create_array(tmp_path / "a", data=values, **options)
    assert len(list((tmp_path / "a").glob("*.*"))) < 20
    array = torchzarr.open(tmp_path / "a", "numpy")
    torchzarr.keep_unpacked(kept)
    try:
        for threads in (1, 4):
            for size in [(9, 11), (30, 40), (1, 1), (90, 80)]:
                starts = np.stack([rng.integers(0, n - m + 1, 100) for n, m in zip(values.shape, size)], 1)
                wanted = np.stack([values[y : y + size[0], x : x + size[1]] for y, x in starts])
                found = array.crops(starts, size, threads=threads)
                np.testing.assert_array_equal(found, wanted.astype(found.dtype))
    finally:
        torchzarr.keep_unpacked(1 << 28)


def test_crops_from_a_damaged_chunk(tmp_path):
    zarr.create_array(tmp_path / "a", data=np.arange(100), chunks=10, compressors=CODECS["zstd"])
    (tmp_path / "a/c/3").write_bytes(b"nothing")
    array = torchzarr.open(tmp_path / "a")
    assert array.crops([1, 2, 41, 42], (5,)).shape == (4, 5)
    for starts in [[31, 32, 33], [1, 2, 28, 29, 41], [31]]:
        with pytest.raises(OSError, match="a"):
            array.crops(starts, (5,), threads=3)


def test_several_arrays(store):
    group = torchzarr.open(store)
    names = ["temperature", "surface/wind"]
    for index in (..., 3, [7, 2], (slice(2, 9, 3), 1), (5, [1, 0], slice(4))):
        found = group.read(names, index)
        assert list(found) == names
        for name in names:
            assert torch.equal(found[name], group[name][index])
    with pytest.raises(KeyError):
        group.read(["temperature", "nothing"])
    with pytest.raises(TypeError, match="is a group"):
        group.read(["surface"])


def test_what_is_there(store):
    group = torchzarr.open(store)
    assert (group.arrays, group.groups) == (["height", "temperature"], ["surface"])
    assert list(group) == group.keys() == ["height", "surface", "temperature"]
    assert group.attributes == {"model": "none"} and group.path == store
    array = group["temperature"]
    assert (array.shape, array.ndim, array.chunks, array.shards) == ((12, 7, 20, 30), 4, (4, 5, 6, 7), None)
    assert (array.dtype, array.fill_value, len(array), bool(array)) == ("int16", -999, 12, True)
    assert array.dimensions == ["time", "level", "y", "x"] and array.attributes == {"scale_factor": 0.1}
    assert repr(array) == '<torchzarr.Dataset "temperature": shape [12, 7, 20, 30], chunks [4, 5, 6, 7], dtype int16>'
    assert "2 arrays, 1 groups" in repr(group)
    assert "surface/wind" in group and "surface/rain" not in group and "../a.zarr" not in group
    # An array on its own is a store as well.
    assert torch.equal(torchzarr.open(store / "temperature")[:], array[:])
    with pytest.raises(FileNotFoundError):
        torchzarr.open(store / "nothing")
    with pytest.raises(FileNotFoundError):
        torchzarr.open(store.parent)


@pytest.mark.parametrize("path", ["", "surface", "surface/wind"])
def test_other_processes(store, path):
    root = torchzarr.open(store, "numpy")
    one = root[path] if path else root
    other = pickle.loads(pickle.dumps(one))
    assert (type(other), other.path, repr(other)) == (type(one), one.path, repr(one))
    if path == "surface/wind":
        assert isinstance(other[0], np.ndarray)
        np.testing.assert_array_equal(other[:], one[:])


class Times(torch.utils.data.Dataset):
    def __init__(self, path):
        self.store = torchzarr.open(path)

    def __len__(self):
        return 12

    def __getitem__(self, i):
        return self.store.read(["temperature", "surface/wind"], i)


def test_workers(store):
    once = torchzarr.open(store).read(["temperature", "surface/wind"])
    for context in {"fork", "spawn"}.intersection(multiprocessing.get_all_start_methods()):
        loader = torch.utils.data.DataLoader(Times(store), batch_size=5, num_workers=2, multiprocessing_context=context)
        batches = list(loader)
        for name, values in once.items():
            assert torch.equal(torch.cat([batch[name] for batch in batches]), values)


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.filterwarnings("ignore")
def test_times(tmp_path, version):
    for name in ("datetime64[ns]", "datetime64[D]", "timedelta64[s]", "timedelta64[10us]"):
        values = np.array([0, -5, 10**12, np.iinfo("i8").min]).astype(name)
        array = zarr.create_array(
            tmp_path / name,
            shape=(6,),
            dtype=name,
            chunks=(2,),
            zarr_format=version,
            fill_value=np.array("NaT", name)[()],
        )
        array[:4] = values
        ours = torchzarr.open(tmp_path / name)
        assert (ours.dtype, ours.time_type) == ("int64", name)
        assert ours.fill_value == np.iinfo("i8").min
        np.testing.assert_array_equal(ours[:].numpy().astype(name), array[:])
        np.testing.assert_array_equal(ours[:4].numpy(), values.astype("i8"))


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.filterwarnings("ignore")
def test_values_where_nobody_wrote(tmp_path, version):
    cases = [("f4", 1e20), ("f4", np.nan), ("f2", 0.1), ("f2", np.inf), ("c8", 1 - 2j), ("c16", 0.1j), ("?", True)]
    cases += [("u8", 2**64 - 1), ("i1", -128), ("f8", -0.1), ("u2", 7), ("i4", 0), ("<U5", "none"), (str, "nothing")]
    for i, (dtype, fill) in enumerate(cases):
        array = zarr.create_array(
            tmp_path / str(i), shape=(5,), dtype=dtype, chunks=(2,), fill_value=fill, zarr_format=version
        )
        ours = torchzarr.open(tmp_path / str(i))
        wanted = np.dtype(dtype).type(fill).item() if dtype is not str else fill
        np.testing.assert_equal(ours.fill_value, wanted)
        assert type(ours.fill_value) is type(wanted)
        if isinstance(fill, str):
            array[1] = "x"
            assert ours[:] == list(array[:]) == [fill, "x", fill, fill, fill]
        else:
            np.testing.assert_array_equal(ours[:], array[:])


def test_no_value_where_nobody_wrote(tmp_path):
    zarr.create_array(tmp_path / "a", shape=(5,), dtype="i4", chunks=(2,), fill_value=None, zarr_format=2)
    assert torchzarr.open(tmp_path / "a").fill_value is None


def test_texts_and_their_indices(tmp_path):
    texts = np.array([[f"{i}-{j}" for j in range(4)] for i in range(5)])
    zarr.create_array(tmp_path / "a", data=texts, chunks=(2, 3))
    array = torchzarr.open(tmp_path / "a")
    assert array.dtype == "str"
    for key in [..., 2, (2, 3), (slice(1, 4, 2), 0), [3, 0], (slice(None), [1, 1]), (-1, slice(0, 0)), slice(3, 3)]:
        assert array[key] == texts[key].tolist(), key
    with pytest.raises(TypeError, match="text"):
        array.read(out=torch.zeros(5, 4))


def test_libraries_and_devices(store):
    wanted = torchzarr.open(store)["height"][:]
    assert isinstance(torchzarr.open(store, "numpy")["height"][:], np.ndarray)
    assert isinstance(torchzarr.open(store, None)["height"][:], torchzarr.Array)
    assert torchzarr.open(store, device="meta")["height"][:].device.type == "meta"
    assert torchzarr.open(store, device="cpu")["height"][:].device.type == "cpu"
    found = torchzarr.open(store, "numpy")["height"].read(library="torch")
    assert torch.equal(found, wanted)
    with pytest.raises(TypeError, match="device is for tensors of PyTorch"):
        torchzarr.open(store, "numpy", "cuda")
    with pytest.raises(OSError, match="no zip file"):
        torchzarr.open(b"PK")
    with pytest.raises(TypeError, match="takes a path"):
        torchzarr.open(5)


def test_a_description_that_changes(tmp_path):
    """An array that was asked for by its name stays open, but only for as long as its files say the same."""
    group = zarr.open_group(tmp_path / "store", mode="w", zarr_format=2)
    for name in ("some", "none"):
        group.create_array(name, data=np.arange(6), chunks=(2,), attributes={"round": 0} if name == "some" else None)
    (tmp_path / "store/none/.zattrs").unlink(missing_ok=True)
    zarr.open_group(tmp_path / "store/new", mode="w", zarr_format=3).create_array("some", data=np.arange(6))
    store = torchzarr.open(tmp_path / "store")
    names = ["some", "none", "new/some"]
    for turn in range(1, 5):
        for name in names:
            assert store[name].attributes.get("round", 0) == turn - 1
        if turn > 2:
            # The files are old enough now that the arrays stay open.
            time.sleep(4)
            assert [store[name].attributes.get("round", 0) for name in names] == [turn - 1] * 3
        for name in names:
            zarr.open_array(tmp_path / "store" / name, mode="r+").attrs["round"] = turn
    zarr.open_group(tmp_path / "store", mode="r+").create_array("some", data=np.arange(3.0), overwrite=True)
    assert store["some"].shape == (3,) and store["some"].dtype == "float64"


@pytest.mark.parametrize("compressors", [None, "auto"])
@pytest.mark.parametrize("width", [None, 1, 3])
def test_many_short_rows(tmp_path, compressors, width):
    """Rows of a few bytes, for which the library should not do anything one by one."""
    count = 60_000
    trailing = () if width is None else (width,)
    for dtype, chunk in [("i1", 25_000), ("<f4", 7000), (">i2", 60_000), ("<c16", 700)]:
        values = rng.integers(-99, 99, (count, *trailing)).astype(dtype)
        for chunks in {(chunk, *trailing), (chunk, *(1 for _ in trailing))}:
            theirs = zarr.create_array(
                tmp_path / "x", shape=values.shape, chunks=chunks, dtype=dtype, compressors=compressors, overwrite=True
            )
            theirs[:40_000] = values[:40_000]
            expected = np.concatenate([values[:40_000], np.zeros_like(values[40_000:])])
            array = torchzarr.open(tmp_path / "x", library="numpy")
            some = rng.choice(count, 20_000)
            far_apart = np.concatenate([np.arange(5000), np.arange(55_000, count)])
            for key in [
                *(slice(None), slice(3, -5), slice(1, None, 2), slice(5, 50_000, 37), slice(None, None, 5000)),
                *(rng.random(count) < 0.3, rng.random(count) < 0.001, some, np.sort(some), some[:9], far_apart),
            ]:
                np.testing.assert_array_equal(array[key], expected[key])
                if width == 3:
                    np.testing.assert_array_equal(array[key, 1], expected[key, 1])
                    if isinstance(key, slice):
                        np.testing.assert_array_equal(array[key, ::2], expected[key, ::2])
            starts = rng.integers(0, count - 40, (50, 1))
            crops = array.crops(np.pad(starts, ((0, 0), (0, len(trailing)))), size=(40, *trailing))
            np.testing.assert_array_equal(crops, np.stack([expected[start : start + 40] for (start,) in starts]))
