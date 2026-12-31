"""What torchzarr writes, as zarr-python and TensorStore read it."""

import json
import math
import multiprocessing
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pytest
import torch
import zarr
import zarr.codecs
import zarr.codecs.numcodecs as theirs

import torchzarr

pytestmark = pytest.mark.filterwarnings("ignore")

INTEGERS = ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"]
FLOATS = ["float16", "float32", "float64"]
TYPES = [*INTEGERS, *FLOATS, "bool", "complex64", "complex128"]


def numbers(rng, dtype, shape):
    walk = np.cumsum(rng.integers(-3, 4, math.prod(shape))).reshape(shape)
    if dtype == "bool":
        return walk % 3 == 0
    if dtype.startswith("complex"):
        return (walk + 1j * rng.random(shape)).astype(dtype)
    return (abs(walk) % 100 if dtype in INTEGERS else walk / 8).astype(dtype)


def index(rng, shape):
    """Something that a write can be for: numbers, slices and at most one list."""
    has_list, picks = False, []
    for length in shape:
        kind = rng.integers(0, 6)
        start = int(rng.integers(0, length))
        if kind == 0:
            picks.append(start - length)
        elif kind == 1:
            picks.append(slice(start, int(rng.integers(start, length + 1)), int(rng.integers(1, 4))))
        elif kind == 2 and not has_list and all(isinstance(pick, slice) for pick in picks):
            has_list = True
            picks.append(rng.integers(0, length, rng.integers(0, 6)).tolist())
        else:
            stop = int(rng.integers(start, length + 1))
            picks.append(slice(None) if kind == 3 else slice(start, stop))
    if has_list:
        # A number behind a list is an index of its own kind for NumPy.
        picks = [slice(pick, pick + 1) if isinstance(pick, int) and pick >= 0 else pick for pick in picks]
        picks = [slice(pick, pick + 1 or None) if isinstance(pick, int) else pick for pick in picks]
    return tuple(picks)


def check(path, expected, name="x"):
    """What the array has, for this library and for zarr-python."""
    ours = torchzarr.open(path, "numpy")[name]
    found = zarr.open(path, mode="r")[name][...]
    assert found.dtype == expected.dtype
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(ours[...], expected)


@pytest.mark.parametrize("seed", range(24))
def test_many_writes(tmp_path, seed):
    """Random writes into random arrays. NumPy has the same values in memory."""
    rng = np.random.default_rng(seed)
    for turn in range(3):
        path, version, dtype = tmp_path / str(turn), int(rng.integers(2, 4)), str(rng.choice(TYPES))
        shape = tuple(int(length) for length in rng.integers(1, 40, rng.integers(0, 4)))
        chunks = tuple(int(rng.integers(1, length + 5)) for length in shape)
        shards = tuple(int(chunk * rng.integers(1, 5)) for chunk in chunks) if version == 3 and turn == 1 else None
        fill = numbers(rng, dtype, (1,))[0].item()
        codecs = [None, [], ["blosc"], ["gzip"], ["lz4"]][rng.integers(0, 5)]
        order = str(rng.choice(["C", "F"]))
        group = torchzarr.create(path, version=version)
        array = group.create_array(
            "x", shape=shape, dtype=dtype, chunks=chunks, shards=shards, codecs=codecs, fill_value=fill, order=order
        )
        expected = np.full(shape, fill, dtype)
        assert (array.shape, array.chunks, array.shards) == (shape, chunks, shards)
        for step in range(8):
            if step == 4 and shape:
                axis, longer = int(rng.integers(0, len(shape))), list(expected.shape)
                longer[axis] = int(rng.integers(0, 20))
                more = numbers(rng, dtype, longer)
                array.append(more, axis)
                expected = np.concatenate([expected, more], axis)
            elif step == 6 and shape:
                smaller = [int(rng.integers(1, length + 1)) for length in expected.shape]
                array.resize(smaller)
                expected = expected[tuple(slice(length) for length in smaller)]
                bigger = [length + int(rng.integers(0, 9)) for length in smaller]
                array.resize(bigger)
                expected = np.pad(
                    expected, [(0, b - s) for s, b in zip(smaller, bigger, strict=True)], constant_values=fill
                )
            key = index(rng, expected.shape)
            values = numbers(rng, dtype, expected[key].shape)
            array[key] = values if step % 2 else torch.from_numpy(np.asarray(values))
            expected[key] = values
            check(path, expected)
        assert not [file for file in path.rglob("*") if file.name.endswith(".part")]


def test_only_what_has_values_has_a_file(tmp_path):
    values = np.zeros((40, 10), "f4")
    values[25, 3] = 1
    for shards in [None, (20, 10)]:
        path = tmp_path / f"{shards}"
        array = torchzarr.create_array(path, values, chunks=(5, 5), shards=shards)
        files = sorted(file.relative_to(path / "c").as_posix() for file in (path / "c").rglob("*") if file.is_file())
        assert files == (["1/0"] if shards else ["5/0"])
        array[25, 3] = 0
        assert not [file for file in (path / "c").rglob("*") if file.is_file()]
        np.testing.assert_array_equal(array[:], 0)
    # These are not the value for nothing, although they are equal to it or look like it.
    array = torchzarr.create_array(tmp_path / "zero", np.array([-0.0, 0.0]), chunks=1)
    assert np.signbit(zarr.open(tmp_path / "zero")[:]).tolist() == [True, False]
    array = torchzarr.create_array(tmp_path / "nan", np.array([1, np.nan]), chunks=1, fill_value=float("nan"))
    assert [file.name for file in (tmp_path / "nan/c").iterdir()] == ["0"]
    assert math.isnan(array.fill_value) and math.isnan(zarr.open(tmp_path / "nan").fill_value)


NAMES = ["zstd", "gzip", "blosc", "lz4", "zlib", "bz2", "lzma", "shuffle", "crc32c", "crc32", "adler32", "fletcher32"]


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("name", [*NAMES, "pcodec", "jenkins_lookup3", "delta", "nothing"])
def test_names_of_codecs(tmp_path, version, name):
    values = numbers(np.random.default_rng(1), "int32", (50, 30))
    codecs = [] if name == "nothing" else name
    if name == "shuffle":
        codecs = ["shuffle", "zstd"]
    if name == "jenkins_lookup3":
        codecs = [{"id": name, "initval": 3}]
    group = torchzarr.create(tmp_path / "a", version=version)
    group.create_array("x", values, chunks=(20, 20), codecs=codecs)
    check(tmp_path / "a", values)


BLOSC = [("lz4", 5, "shuffle"), ("zstd", 3, "bitshuffle"), ("zlib", 1, "noshuffle"), ("blosclz", 9, "shuffle")]


@pytest.mark.parametrize(
    "codecs",
    [
        *(
            [zarr.codecs.BloscCodec(cname=c, clevel=level, shuffle=s)]
            for c, level, s in [*BLOSC, ("lz4hc", 9, "shuffle")]
        ),
        [
            zarr.codecs.TransposeCodec(order=(1, 0)),
            zarr.codecs.BytesCodec(endian="big"),
            zarr.codecs.ZstdCodec(level=9),
        ],
        [zarr.codecs.GzipCodec(level=9), zarr.codecs.Crc32cCodec()],
        [theirs.BitRound(keepbits=6), theirs.Shuffle(elementsize=4), theirs.LZ4(acceleration=2)],
        [theirs.Quantize(digits=2, dtype="<f4"), {"name": "zstd", "configuration": {"level": 1, "checksum": True}}],
        [theirs.FixedScaleOffset(offset=0, scale=8, dtype="<f4", astype="<i2"), "blosc"],
        [theirs.LZMA(preset=1), theirs.CRC32()],
        [{"name": "scale_offset", "configuration": {"offset": 0.5, "scale": 2.0}}, "bytes", "gzip"],
        ["pcodec", "crc32c"],
    ],
)
@pytest.mark.parametrize("shards", [None, (40, 40)])
def test_codecs_of_zarr(tmp_path, codecs, shards):
    values = numbers(np.random.default_rng(2), "float32", (70, 50))
    group = torchzarr.create(tmp_path / "a")
    group.create_array("x", values, chunks=(20, 10), shards=shards, codecs=codecs)
    found = zarr.open(tmp_path / "a")["x"][...]
    np.testing.assert_array_equal(torchzarr.open(tmp_path / "a", "numpy")["x"][...], found)
    np.testing.assert_allclose(found, values, atol=0.6, rtol=0.02)
    if not any(type(codec).__name__ in ("BitRound", "Quantize") for codec in codecs):
        np.testing.assert_array_equal(found, values)


@pytest.mark.parametrize(
    ("dtype", "codecs"),
    [
        ("f4", [numcodecs.BitRound(8), numcodecs.Zlib(3)]),
        ("f8", [numcodecs.Quantize(1, "<f8"), numcodecs.Blosc("zstd", 5, numcodecs.Blosc.BITSHUFFLE)]),
        ("f8", [numcodecs.FixedScaleOffset(0, 8, "<f8", "<i4"), numcodecs.Delta("<i4", "<i2"), numcodecs.GZip(1)]),
        ("i8", [numcodecs.Delta("<i8"), numcodecs.Shuffle(8), numcodecs.LZ4()]),
        ("u2", [numcodecs.AsType("<i4", "<u2"), numcodecs.BZ2(9)]),
        ("?", [numcodecs.PackBits(), numcodecs.Zstd(3)]),
        ("i4", [numcodecs.Adler32(), numcodecs.LZMA()]),
        ("i2", [numcodecs.Blosc("zlib", 5, numcodecs.Blosc.AUTOSHUFFLE)]),
    ],
)
def test_codecs_of_numcodecs(tmp_path, dtype, codecs):
    name = np.dtype(dtype).name
    values = numbers(np.random.default_rng(3), name, (70, 50))
    group = torchzarr.create(tmp_path / "a", version=2)
    group.create_array("x", values, chunks=(20, 10), codecs=codecs)
    found = zarr.open(tmp_path / "a")["x"][...]
    np.testing.assert_array_equal(torchzarr.open(tmp_path / "a", "numpy")["x"][...], found)
    np.testing.assert_allclose(found, values, atol=0.6 if name.startswith("f") else 0)
    if name[0] != "f":
        np.testing.assert_array_equal(found, values)


@pytest.mark.parametrize("version", [2, 3])
def test_descriptions(tmp_path, version):
    attributes = {"units": "K", "scale": 0.1, "flags": [1, None, True, {"a": "é"}], "big": 2**63, "nan": float("nan")}
    group = torchzarr.create(tmp_path / "g", version=version, attributes={"title": "all"})
    options = {"chunks": (2, None), "dimensions": ["time", "x"], "attributes": attributes, "separator": "/"}
    array = group.create_array("deep/down/t", np.arange(6, dtype="f8").reshape(3, 2), fill_value=-1.5, **options)
    theirs = zarr.open(tmp_path / "g")
    assert dict(theirs.attrs) == {"title": "all"}
    assert theirs["deep/down/t"].chunks == (2, 2)
    assert theirs["deep/down/t"].fill_value == -1.5
    assert theirs["deep/down/t"].attrs["flags"] == attributes["flags"]
    assert theirs["deep/down/t"].attrs["big"] == 2**63
    assert (tmp_path / "g/deep/down/t" / ("c/0/0" if version == 3 else "0/0")).is_file()
    assert array.dimensions == ["time", "x"]
    if version == 3:
        assert theirs["deep/down/t"].metadata.dimension_names == ("time", "x")
    array.attributes = {"a": 1}
    array.update_attributes({"b": [2]})
    assert {**array.attributes, "_ARRAY_DIMENSIONS": 0} == {"a": 1, "b": [2], "_ARRAY_DIMENSIONS": 0}
    assert zarr.open(tmp_path / "g")["deep/down/t"].attrs["b"] == [2]
    group.update_attributes({"more": 2})
    assert group.attributes == dict(zarr.open(tmp_path / "g").attrs) == {"title": "all", "more": 2}
    group["deep"].attributes = {"c": 3}
    assert torchzarr.open(tmp_path / "g")["deep"].attributes == {"c": 3}
    assert group.groups == ["deep"]


def test_attributes_keep_what_nobody_knows(tmp_path):
    array = torchzarr.create_array(tmp_path / "a", np.arange(5))
    path = tmp_path / "a/zarr.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"other": {"must_understand": False, "x": 0.1}}))
    array = torchzarr.open(tmp_path / "a", mode="r+")
    array.attributes = {"a": 1}
    array.append([5, 6])
    assert json.loads(path.read_text())["other"] == {"must_understand": False, "x": 0.1}
    assert array[:].tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert array.attributes == {"a": 1}


@pytest.mark.parametrize("version", [2, 3])
def test_text(tmp_path, version):
    group = torchzarr.create(tmp_path / "g", version=version)
    names = [["a", "", "ä€"], ["long" * 100, "x", "y"], ["1", "2", "3"]]
    array = group.create_array("names", names, chunks=(2, 2), fill_value="?")
    assert array.dtype == "str"
    array[1, 1:] = ["new", "text"]
    array[2, 0] = "one"
    array.append([["p", "q", "r"]])
    names[1][1:], names[2][0] = ["new", "text"], "one"
    names.append(["p", "q", "r"])
    assert array[:] == names
    assert zarr.open(tmp_path / "g")["names"][:].tolist() == names
    array.resize((5, 3))
    assert array[4] == ["?", "?", "?"]
    array.resize((3, 2))
    array.resize((3, 3))
    assert array[:, 2] == ["?", "?", "?"]
    if version == 3:
        shards = group.create_array("shards", names, chunks=(1, 1), shards=(2, 4), codecs=["gzip", "crc32c"])
        shards[3] = "all"
        assert zarr.open(tmp_path / "g")["shards"][:].tolist() == [*names[:3], ["all"] * 3]

    array = group.create_array("fixed", ["ab", "é"], dtype="U3", chunks=1)
    array[1] = "xyz"
    group.create_array("bytes", np.array([b"ab", b"c"]), fill_value=b"no")
    group.create_array("blobs", [b"\0\1", b""])
    group.create_array("numpy", np.array(["ab", "cde"]))
    found = zarr.open(tmp_path / "g")
    assert found["fixed"][:].tolist() == array[:] == ["ab", "xyz"]
    assert found["bytes"][:].tolist() == [b"ab", b"c"]
    assert found["bytes"].fill_value == b"no"
    assert found["blobs"][:].tolist() == group["blobs"][:] == [b"\0\1", b""]
    assert found["numpy"].dtype == "<U3"
    with pytest.raises(NotImplementedError, match="empty text is"):
        array[0] = "wxyz"
    with pytest.raises(TypeError, match="the array has text, and this is int"):
        group["names"][0, 0] = 1


@pytest.mark.parametrize("version", [2, 3])
def test_times_and_raw_bytes(tmp_path, version):
    group = torchzarr.create(tmp_path / "g", version=version)
    times = np.arange("2026-12-30", "2027-01-05", dtype="M8[D]").astype("M8[ns]")
    array = group.create_array("t", times, chunks=4)
    group.create_array("d", np.arange(5).astype("m8[10us]"))
    group.create_array("raw", np.frombuffer(bytes(range(12)), "V4"))
    assert array.time_type == "datetime64[ns]"
    array[2] = times[0].astype("i8").item()
    array[3:5] = times[:2]
    found = zarr.open(tmp_path / "g")
    np.testing.assert_array_equal(found["t"][:], times[[0, 1, 0, 0, 1, 5]])
    np.testing.assert_array_equal(found["d"][:], np.arange(5).astype("m8[10us]"))
    assert found["raw"][:].tobytes() == bytes(range(12))
    assert group["raw"].value_shape == (4,)
    with pytest.raises(TypeError, match=r"the array has datetime64\[ns\], and the values are datetime64\[s\]"):
        array[:2] = times[:2].astype("M8[s]")


@pytest.mark.parametrize("version", [2, 3])
def test_records(tmp_path, version):
    group = torchzarr.create(tmp_path / "g", version=version)
    x, y = torch.arange(20, dtype=torch.int32), torch.rand(20, dtype=torch.float64)
    array = group.create_array("r", {"x": x, "y": y}, chunks=6, fill_value={"x": 7})
    array[3:5] = {"y": y[:2], "x": 9}
    array.append({"x": x[:3], "y": y[:3]})
    expected = np.zeros(23, [("x", "<i4"), ("y", "<f8")])
    expected["x"], expected["y"] = np.r_[x, x[:3]], np.r_[y, y[:3]]
    expected["x"][3:5], expected["y"][3:5] = 9, y[:2]
    found = zarr.open(tmp_path / "g")["r"]
    np.testing.assert_array_equal(found[:], expected)
    assert found.fill_value["x"] == 7
    array[1:3] = expected[5:7]
    np.testing.assert_array_equal(array["y"][1:3], expected["y"][5:7])
    with pytest.raises(KeyError, match="nothing for the field y"):
        array[0] = {"x": 1}
    with pytest.raises(KeyError, match="no field with the name z"):
        array[0] = {"x": 1, "y": 2, "z": 3}
    with pytest.raises(ValueError, match="together with the others"):
        array["x"][0] = 1
    kind = [("a", "<i2"), ("b", [("c", "<f4"), ("d", "S3")])] + ([("e", "<f4", (2, 2))] if version == 2 else [])
    values = np.zeros(5, kind)
    values["a"], values["b"]["d"] = np.arange(5), b"abc"
    array = group.create_array("nested", values, chunks=2)
    np.testing.assert_array_equal(np.frombuffer((tmp_path / "g/nested").exists() * b"", kind), values[:0])
    assert array["b"]["d"][:] == ["abc"] * 5
    if version == 3:
        np.testing.assert_array_equal(zarr.open(tmp_path / "g")["nested"][:], values)


def test_bfloat16(tmp_path):
    tensorstore = pytest.importorskip("tensorstore")
    values = torch.randn(30, 7, dtype=torch.bfloat16)
    for version, driver in [(2, "zarr"), (3, "zarr3")]:
        path = tmp_path / str(version)
        array = torchzarr.create_array(path, values, chunks=(8, 8), version=version, fill_value=1)
        assert torch.equal(array[:], values)
        store = {"driver": driver, "kvstore": {"driver": "file", "path": str(path)}}
        found = tensorstore.open(store).result().read().result()
        np.testing.assert_array_equal(found.astype("f4"), values.float().numpy())


def test_shards_as_tensorstore_reads_them(tmp_path):
    tensorstore = pytest.importorskip("tensorstore")
    values = numbers(np.random.default_rng(8), "uint16", (100, 90))
    options = {"chunks": (10, 16), "shards": (40, 32), "codecs": ["blosc", "crc32c"]}
    array = torchzarr.create_array(tmp_path / "a", values, **options)
    store = {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(tmp_path / "a")}}
    found = tensorstore.open(store).result()
    np.testing.assert_array_equal(found.read().result(), values)
    found[5:60, 7] = 3
    array[50:61, 3:20] = values[:11, 1:18]
    values[5:60, 7] = 3
    values[50:61, 3:20] = values[:11, 1:18].copy()
    np.testing.assert_array_equal(tensorstore.open(store).result().read().result(), array[:].numpy())


def test_what_can_be_written(tmp_path):
    group = torchzarr.create(tmp_path / "g")
    array = group.create_array("x", shape=(4, 3), dtype=torch.float32, chunks=2)
    expected = torch.zeros(4, 3)
    for key, value in [
        ((slice(None), 0), torch.randn(4, 8)[:, 3]),
        (0, torch.randn(3, requires_grad=True)),
        ((slice(1, 3), slice(None)), torch.randn(3, 2).T),
        ((slice(None, None, 2), slice(None)), np.asfortranarray(np.random.rand(2, 3).astype("f4"))),
        ((3, slice(None)), np.arange(3, dtype=">f4")),
        ((slice(None), 1), [1, 2.5, -3, float("inf")]),
        (([True, False, False, True], slice(None)), torch.ones(2, 3)),
        (([2, 1], 0), (7, 8)),
        ((1, 1), np.float32(5)),
        ((2, slice(None)), torch.tensor(6.0)),
        ((slice(0, 0), slice(None)), torch.zeros(0, 3)),
    ]:
        array[key] = value
        with torch.no_grad():
            expected[key] = torch.as_tensor(np.array(value.detach() if hasattr(value, "detach") else value, dtype="f4"))
        assert torch.equal(array[:], expected), key
    jax = pytest.importorskip("jax")
    array[1:3] = jax.numpy.ones((2, 3), "float32")
    assert array[1:3].sum() == 6
    group.create_array("y", jax.numpy.arange(5))
    assert group["y"][:].tolist() == [0, 1, 2, 3, 4]


def test_what_cannot_be_written(tmp_path):
    group = torchzarr.create(tmp_path / "g")
    array = group.create_array("x", np.zeros((4, 3), "f4"))
    for key, values, error, words in [
        (slice(2), np.zeros((2, 3)), TypeError, "the array has float32, and the values are float64"),
        (slice(2), np.zeros((3, 3), "f4"), ValueError, r"the shape \[3, 3\], and the places for them have \[2, 3\]"),
        (slice(2), [[1, 2], [1]], ValueError, "different lengths"),
        ((0, 0), "a", OSError, "is no float32"),
        ((4, 0), 1, IndexError, "is not on axis 0"),
        ("x", 1, TypeError, "an index has"),
        ((0, 0), object(), TypeError, "cannot be in a description"),
    ]:
        with pytest.raises(error, match=words):
            array[key] = values
    with pytest.raises(ValueError, match="does not follow"):
        array.append(np.zeros((4, 4), "f4"))
    with pytest.raises(ValueError, match="does not follow"):
        array.append(np.zeros((4, 3), "f4"), 2)
    with pytest.raises(ValueError, match="is no shape for 2 axes"):
        array.resize(5)
    np.testing.assert_array_equal(array[:], 0)
    integers = group.create_array("i", np.zeros(3, "i1"))
    with pytest.raises(OSError, match="is no int8"):
        integers[0] = 1.5
    with pytest.raises(OSError, match="is no int8"):
        integers[0] = 200


@pytest.mark.parametrize(
    ("options", "words"),
    [
        ({"shape": 3}, "needs data, or a shape and a dtype"),
        ({"shape": 3, "dtype": "f4", "chunks": (2, 2)}, r"chunks of \[2, 2\] do not fit"),
        ({"shape": 3, "dtype": "f4", "chunks": 0}, "do not fit"),
        ({"shape": 9, "dtype": "f4", "chunks": 2, "shards": 5}, "do not fill shards"),
        ({"shape": 9, "dtype": "f4", "chunks": 2, "shards": 4, "version": 2}, "has no shards"),
        ({"shape": 9, "dtype": "f4", "version": 4}, "no version 4"),
        ({"shape": 9, "dtype": "f4", "dimensions": ["a", "b"]}, "are not the names of 1 axes"),
        ({"shape": 9, "dtype": "f4", "separator": "-"}, "separator"),
        ({"shape": 9, "dtype": "f4", "order": "K"}, "the order is"),
        ({"shape": 9, "dtype": "f4", "codecs": 5}, "is no codec"),
        ({"shape": 9, "dtype": "f4", "codecs": [{"level": 5}]}, "is no codec"),
        ({"shape": 9, "dtype": "f4", "codecs": "brotli"}, "brotli, which this version does not read"),
        ({"shape": 9, "dtype": "f4", "codecs": "zfpy"}, "does not write zfp"),
        ({"shape": 9, "dtype": "f4", "codecs": {"name": "transpose"}, "version": 2}, "has no transpose"),
        ({"shape": 9, "dtype": "O"}, "no objects of Python"),
        ({"shape": 9, "dtype": "int4", "fill_value": 8}, "8 is no int4"),
        ({"data": np.arange(5, dtype="u1"), "dtype": "uint2"}, "4 is no uint2"),
        ({"shape": 9, "dtype": "f4", "fill_value": "x"}, "is no float32"),
        ({"data": [1, "a"]}, "different types"),
        ({"data": []}, "has no type"),
        ({"data": np.zeros(3), "dtype": "f4"}, "Convert them first"),
    ],
)
def test_arrays_that_cannot_be_made(tmp_path, options, words):
    with pytest.raises((ValueError, TypeError, OSError, NotImplementedError), match=words):
        torchzarr.create_array(tmp_path / "a", **options)
    assert not (tmp_path / "a").exists()


def test_nothing_is_replaced_by_accident(tmp_path):
    group = torchzarr.create(tmp_path / "g")
    group.create_array("x", [1, 2, 3])
    group.create_array("sub/y", [1])
    for make in [
        lambda: torchzarr.create(tmp_path / "g"),
        lambda: group.create_array("x", [4]),
        lambda: group.create_group("x"),
        lambda: group.create_array("sub", [4]),
    ]:
        with pytest.raises(ValueError, match="there is a group or an array of Zarr already"):
            make()
    with pytest.raises(ValueError, match="x is an array, and has room for nothing"):
        group.create_array("x/z", [4])
    (tmp_path / "g/other").mkdir()
    (tmp_path / "g/other/thesis.txt").write_text("all of it")
    for overwrite in [False, True]:
        with pytest.raises(ValueError, match="this folder has something else in it"):
            group.create_array("other", [4], overwrite=overwrite)
    assert (tmp_path / "g/other/thesis.txt").read_text() == "all of it"
    with pytest.raises(KeyError):
        del group["other"]
    for name in ["../h", "/h", "", "a/../b"]:
        with pytest.raises((ValueError, OSError), match="is not in this group"):
            group.create_array(name, [4])
    group.create_array("x", [4.5], overwrite=True)
    assert group["x"][:].tolist() == [4.5]
    del group["sub"]
    assert group.keys() == ["x"]
    assert not (tmp_path / "g/sub").exists()
    group = torchzarr.create(tmp_path / "g", overwrite=True)
    assert group.keys() == []


def test_only_who_asks_for_it_can_change_something(tmp_path):
    torchzarr.create(tmp_path / "g").create_array("x", [1, 2, 3])
    group = torchzarr.open(tmp_path / "g")
    for change in [
        lambda: group["x"].__setitem__(0, 5),
        lambda: group["x"].append([5]),
        lambda: group["x"].resize(5),
        lambda: group.create_group("y"),
        lambda: group.create_array("y", [1]),
        lambda: group.__delitem__("x"),
        lambda: group.update_attributes({"a": 1}),
        lambda: group.consolidate(),
    ]:
        with pytest.raises(PermissionError, match="open for reading"):
            change()
    group = pickle.loads(pickle.dumps(torchzarr.open(tmp_path / "g", mode="r+")))
    group["x"][0] = 5
    assert pickle.loads(pickle.dumps(group["x"]))[:].tolist() == [5, 2, 3]
    with pytest.raises(ValueError, match="the mode is"):
        torchzarr.open(tmp_path / "g", mode="w")


@pytest.mark.parametrize("version", [2, 3])
def test_one_file_for_all_descriptions(tmp_path, version):
    xarray = pytest.importorskip("xarray")
    group = torchzarr.create(tmp_path / "g", version=version, attributes={"title": "t"})
    group.create_array("x", np.arange(4.0), dimensions=["x"])
    group.create_array("sub/y", np.arange(6.0).reshape(2, 3), dimensions=["a", "b"], attributes={"units": "m"})
    group.consolidate()
    theirs = zarr.open_consolidated(tmp_path / "g")
    assert theirs.metadata.consolidated_metadata is not None
    assert sorted(name for name, _ in theirs.members(max_depth=None)) == ["sub", "sub/y", "x"]
    np.testing.assert_array_equal(theirs["sub/y"][:], np.arange(6.0).reshape(2, 3))
    far = torchzarr.open(__import__("fsspec").get_mapper(str(tmp_path / "g")))
    assert far["sub/y"].attributes["units"] == "m"
    dataset = xarray.open_zarr(tmp_path / "g")
    np.testing.assert_array_equal(dataset.x, np.arange(4.0))


def append(path, count):
    array = torchzarr.open(path, mode="r+")
    for _ in range(count):
        array.append([1, 2, 3, 4, 5])


def fill(path, start):
    array = torchzarr.open(path, mode="r+")
    for i in range(start, 400, 4):
        array[i] = i


def come_and_go(path, start):
    """Every third time, the chunk has nothing but zeros for a moment, unless others have written to it."""
    array = torchzarr.open(path, mode="r+")
    for i in range(150):
        array[start] = 0 if i % 3 else i
        array[start + 4 : start + 5] = i
        array[start + 4] = 0
        assert array[start] == (0 if i % 3 else i)
    array[start] = start + 1


@pytest.mark.parametrize("shards", [None, 8])
def test_files_that_come_and_go(tmp_path, shards):
    torchzarr.create_array(tmp_path / "a", shape=8, dtype="int32", chunks=8, shards=shards, codecs=[])
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=come_and_go, args=(tmp_path / "a", i)) for i in range(4)]
    [process.start() for process in processes]
    [process.join() for process in processes]
    assert all(process.exitcode == 0 for process in processes)
    assert torchzarr.open(tmp_path / "a")[:].tolist() == [1, 2, 3, 4, 0, 0, 0, 0]


@pytest.mark.parametrize("shards", [None, 8])
def test_a_change_waits_for_a_file_that_is_just_made(tmp_path, shards):
    """Whoever makes a file writes all of it at once, just after it has its name."""
    array = torchzarr.create_array(tmp_path / "a", torch.arange(8), chunks=8, shards=shards, codecs=[])
    path = tmp_path / "a" / "c" / "0"
    whole = path.read_bytes()
    with ThreadPoolExecutor(1) as other:
        for i in range(10):
            path.unlink()
            with open(path, "xb", buffering=0) as file:
                change = other.submit(array.__setitem__, 0, -i)
                time.sleep(0.002)
                file.write(whole)
            change.result()
            assert array[:].tolist() == [-i, 1, 2, 3, 4, 5, 6, 7]


def write_all(path, _):
    array = torchzarr.open(path, mode="r+")
    for i in range(1, 200):
        array[:] = i
        # Whoever writes one of them has seen all others as one of these left them.
        assert len(set(array[1:].tolist())) == 1


def write_one(path, _):
    array = torchzarr.open(path, mode="r+")
    for i in range(200):
        array[0] = -i


def test_all_places_and_one_at_the_same_time(tmp_path):
    array = torchzarr.create_array(tmp_path / "a", torch.ones(5000, dtype=torch.int32), chunks=5000, codecs=[])
    context = multiprocessing.get_context("spawn")
    work = [write_all, write_one, write_one]
    processes = [context.Process(target=target, args=(tmp_path / "a", 0)) for target in work]
    [process.start() for process in processes]
    [process.join() for process in processes]
    assert all(process.exitcode == 0 for process in processes)
    assert array[1:].unique().tolist() == [199]


@pytest.mark.parametrize("shards", [None, 70])
def test_several_processes_write_the_same_files(tmp_path, shards):
    options = {"dtype": "int32", "chunks": 7, "shards": shards}
    torchzarr.create_array(tmp_path / "appended", shape=0, **options)
    torchzarr.create_array(tmp_path / "filled", shape=400, **options)
    context = multiprocessing.get_context("spawn")
    work = [(append, (tmp_path / "appended", 20))] * 4 + [(fill, (tmp_path / "filled", i)) for i in range(4)]
    processes = [context.Process(target=target, args=args) for target, args in work]
    [process.start() for process in processes]
    [process.join() for process in processes]
    assert all(process.exitcode == 0 for process in processes)
    assert torchzarr.open(tmp_path / "appended")[:].tolist() == [1, 2, 3, 4, 5] * 80
    assert torchzarr.open(tmp_path / "filled")[:].tolist() == list(range(400))


def test_several_threads_write_the_same_chunk(tmp_path):
    array = torchzarr.create_array(tmp_path / "a", shape=(300, 4), dtype="int64", chunks=(100, 4))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: array.__setitem__(i, i), range(300)))
    assert torch.equal(array[:, 2], torch.arange(300))


def test_reads_after_writes(tmp_path):
    """What stays in memory of a chunk is not used any more."""
    array = torchzarr.create_array(tmp_path / "a", np.zeros((8, 8), "i4"), chunks=(4, 4), fill_value=5)
    other = torchzarr.open(tmp_path / "a")
    for i in range(1, 30):
        array[i % 8, 3] = i
        assert array[i % 8, 3] == other[i % 8, 3] == i
        assert array[i % 8, 2] == other[i % 8, 2]


def write_too_much(path):
    resource = __import__("resource")
    __import__("signal").signal(__import__("signal").SIGXFSZ, __import__("signal").SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1000, 1000))
    array = torchzarr.open(path, mode="r+")
    with pytest.raises(OSError):
        array[500:] = torch.rand(500)


def test_a_disk_without_room(tmp_path):
    """What was there stays."""
    pytest.importorskip("resource")  # Windows has no limit for the size of files
    values = torch.rand(1000)
    array = torchzarr.create_array(tmp_path / "a", values, chunks=500)
    process = multiprocessing.get_context("spawn").Process(target=write_too_much, args=(tmp_path / "a",))
    process.start()
    process.join()
    assert process.exitcode == 0
    assert torch.equal(array[:], values)
    assert sorted(file.name for file in (tmp_path / "a/c").iterdir()) == ["0", "1"]


def test_usual_chunks(tmp_path):
    group = torchzarr.create(tmp_path / "g")
    for shape, chunks in [
        ((10, 10), (10, 10)),
        ((4000, 5000), (1000, 625)),
        ((10**7,), (625000,)),
        ((), ()),
        ((0, 3), (1, 3)),
    ]:
        array = group.create_array("x", shape=shape, dtype="float32", overwrite=True)
        assert array.shape == shape
        assert array.chunks == chunks, shape
