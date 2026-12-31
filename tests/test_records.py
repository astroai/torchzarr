"""Records, raw bytes, bytes of any length and the small types of numbers."""

import json
import pathlib
import pickle

import numcodecs
import numpy as np
import pytest
import torch
import zarr

import torchzarr

tensorstore = pytest.importorskip("tensorstore")

INNER = np.dtype([("x", "<i2"), ("y", ">f8")])
SKY = np.dtype([("id", "<i4"), ("flux", ">f4"), ("name", "<U5"), ("tag", "S3"), ("ok", "?"), ("at", INNER)])
PLAIN = np.dtype([("id", "<i4"), ("flux", "<f8"), ("time", "<M8[s]"), ("ok", "?")])


def records(dtype, shape, seed=1):
    """Records of this type with something in every field."""
    made, rng = np.zeros(shape, dtype), np.random.default_rng(seed)
    for name in dtype.names:
        kind = dtype[name]
        if kind.names:
            made[name] = records(kind, shape, seed + 1)
        elif kind.kind in "US":
            made[name] = rng.integers(0, 100, shape).astype(kind)
        elif kind.subdtype:
            made[name] = rng.integers(0, 100, made[name].shape)
        else:
            made[name] = rng.integers(0, 100, shape).astype(kind) if kind.kind != "b" else rng.integers(0, 2, shape)
    return made


def same(found, expected):
    """Whether a result has what NumPy has."""
    if expected.dtype.names:
        assert list(found) == list(expected.dtype.names)
        for name in found:
            same(found[name], expected[name])
    elif expected.dtype.kind in "US":
        text = expected.astype(str) if expected.dtype.kind == "U" else np.char.decode(expected, "utf-8")
        assert found == text.tolist()
    elif expected.dtype.kind == "M":
        np.testing.assert_array_equal(found.numpy(), expected.astype("i8"))
    else:
        assert found.dtype == getattr(torch, expected.dtype.name if expected.dtype.kind != "b" else "bool")
        np.testing.assert_array_equal(found.numpy(), expected.astype(expected.dtype.newbyteorder("=")))


INDEXES = [..., 3, slice(2, 19, 3), [5, 1, 1, 9], (slice(None), 2), (slice(4, 12), slice(1, 6, 2)), (7, 3)]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("version", "dtype", "options"),
    [
        (2, SKY, {}),
        (2, SKY, {"compressors": None}),
        (2, SKY, {"compressors": None, "order": "F"}),
        # Blosc does not take times from zarr-python.
        (2, PLAIN, {"compressors": numcodecs.Zlib()}),
        (3, SKY, {}),
        (3, PLAIN, {"compressors": None}),
        (3, PLAIN, {"compressors": None, "serializer": zarr.codecs.BytesCodec(endian="big")}),
        (3, SKY, {"serializer": zarr.codecs.BytesCodec(endian="big"), "shards": (20, 8)}),
    ],
)
def test_records(tmp_path, version, dtype, options):
    data = records(dtype, (23, 8))
    options = {"chunks": (5, 4), "zarr_format": version} | options
    theirs = zarr.create_array(tmp_path / "a", shape=data.shape, dtype=dtype, **options)
    theirs[:20] = data[:20]
    data[20:] = theirs[20:]
    ours = torchzarr.open(tmp_path / "a")
    assert (ours.dtype, ours.fields) == ("record", list(dtype.names))
    for index in INDEXES:
        same(ours[index], data[index])
        for name in dtype.names:
            same(ours[name][index], data[name][index])
        if "at" in dtype.names:
            same(ours["at"]["y"][index], data["at"]["y"][index])
    out = torch.zeros(23, 8, dtype=torch.int32)
    assert ours["id"].read(out=out) is out
    same(out, data["id"])
    starts = [[0, 0], [11, 3], [19, 5]]
    crops = np.stack([data[i : i + 4, j : j + 3] for i, j in starts])
    same(ours.crops(starts, (4, 3)), crops)
    same(ours["flux"].crops(starts, (4, 3)), crops["flux"])
    assert ours["id"].fill_value == 0
    assert list(ours.fill_value) == list(dtype.names)


@pytest.mark.filterwarnings("ignore")
def test_a_field_is_like_an_array(tmp_path):
    data = records(SKY, (9,))
    group = zarr.create_group(tmp_path / "g")
    group.create_array("sky", data=data, chunks=(4,), fill_value=data[1])
    group.create_array("other", data=np.arange(9))
    ours = torchzarr.open(tmp_path / "g")
    y = pickle.loads(pickle.dumps(ours["sky"]["at"]["y"]))
    same(y[:], data["at"]["y"])
    assert repr(y) == '<torchzarr.Dataset "sky" "at" "y": shape [9], chunks [4], dtype float64>'
    read = ours.read(["sky", "other"], slice(2, 5))
    same(read["sky"], data[2:5])
    same(read["other"], np.arange(2, 5))
    assert ours["sky"].fill_value["at"] == {"x": data["at"]["x"][1], "y": data["at"]["y"][1]}
    assert ours["sky"].fill_value["name"] == data["name"][1]
    with pytest.raises(KeyError, match="no field with the name z"):
        ours["sky"]["z"]
    with pytest.raises(KeyError, match="no field"):
        ours["other"]["z"]
    with pytest.raises(TypeError, match="out is for numbers"):
        ours["sky"].read(out=torch.zeros(9))


def write_2(path, dtype, data, chunks, **more):
    """An array of version 2 without a codec, with a type that zarr-python does not write."""
    path.mkdir()
    about = {"zarr_format": 2, "shape": data.shape, "chunks": chunks, "dtype": dtype, "compressor": None}
    about |= {"fill_value": None, "order": "C", "filters": None} | more
    (path / ".zarray").write_text(json.dumps(about))
    for i in range(0, len(data), chunks[0]):
        (path / str(i // chunks[0])).write_bytes(data[i : i + chunks[0]].tobytes())


def test_arrays_in_records(tmp_path):
    dtype = np.dtype([("uvw", ">f4", (3,)), ("vis", "<c8", (2, 2)), ("at", INNER, (2,)), ("flag", "?")], align=True)
    data = records(dtype, (12,))
    names = [["uvw", ">f4", [3]], ["vis", "<c8", [2, 2]], ["at", [["x", "<i2"], ["y", ">f8"]], [2]], ["flag", "|b1"]]
    gap = dtype.itemsize - dtype.fields["flag"][1] - 1
    write_2(tmp_path / "a", [*names, ["", f"|V{gap}"]] if gap else names, data, (4,))
    ours = torchzarr.open(tmp_path / "a")
    assert ours.fields == ["uvw", "vis", "at", "flag"]
    same(ours[:], data)
    same(ours[[7, 2]], data[[7, 2]])
    same(ours["vis"][3:9:2], data["vis"][3:9:2])
    assert ours["vis"].value_shape == (2, 2)
    with pytest.raises(NotImplementedError, match="several records"):
        ours["at"]["x"]


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.filterwarnings("ignore")
def test_bytes(tmp_path, version):
    data = np.frombuffer(np.random.default_rng(2).bytes(70), "V7")
    theirs = zarr.create_array(tmp_path / "raw", shape=10, dtype="V7", chunks=4, zarr_format=version)
    theirs[:] = data
    ours = torchzarr.open(tmp_path / "raw")
    assert (ours.shape, ours.value_shape, ours.dtype) == ((10,), (7,), "uint8")
    assert ours[2:9].numpy().tobytes() == data[2:9].tobytes()
    assert ours[3].tolist() == list(data[3].tobytes())

    blobs = np.array([b"", b"a\0b", b"\xff" * 300, b"c", b"def"], object)
    kind = zarr.core.dtype.VariableLengthBytes()
    theirs = zarr.create_array(tmp_path / "blobs", shape=8, dtype=kind, chunks=3, zarr_format=version, fill_value=b"?")
    theirs[:5] = blobs
    ours = torchzarr.open(tmp_path / "blobs")
    assert (ours.dtype, ours.fill_value) == ("bytes", b"?")
    assert ours[:] == [*blobs, b"?", b"?", b"?"]
    assert ours[[4, 1]] == [b"def", b"a\0b"]
    assert ours[2] == blobs[2]


@pytest.mark.filterwarnings("ignore")
def test_raw_bytes_by_the_name_of_the_specification(tmp_path):
    theirs = zarr.create_array(tmp_path / "a", data=np.frombuffer(bytes(range(12)), "V3"), compressors=None)
    path = pathlib.Path(tmp_path / "a/zarr.json")
    about = json.loads(path.read_text()) | {"data_type": "r24", "fill_value": [1, 2, 3], "shape": [5]}
    path.write_text(json.dumps(about))
    ours = torchzarr.open(tmp_path / "a")
    assert theirs.shape == (4,)
    assert ours.fill_value == [1, 2, 3]
    assert ours[1:4].tolist() == [[3, 4, 5], [6, 7, 8], [9, 10, 11]]


@pytest.mark.parametrize("driver", ["zarr", "zarr3"])
@pytest.mark.parametrize("name", ["bfloat16", "int4", "int2"])
def test_small_numbers(tmp_path, driver, name):
    kind = getattr(tensorstore, name)
    store = {"driver": driver, "kvstore": {"driver": "file", "path": str(tmp_path / "a")}}
    theirs = tensorstore.open(store, create=True, dtype=kind, shape=[4, 6], fill_value=1).result()
    values = np.random.default_rng(3).integers(-2, 2, (4, 6)) * (1 if name == "int2" else 3)
    values = np.clip(values, -8, 7)
    theirs.write(values.astype(kind.numpy_dtype)).result()
    ours = torchzarr.open(tmp_path / "a")
    assert ours.dtype == ("bfloat16" if name == "bfloat16" else "int8")
    assert ours[:].dtype == (torch.bfloat16 if name == "bfloat16" else torch.int8)
    np.testing.assert_array_equal(ours[1:].float().numpy(), values[1:])
    assert ours.fill_value == 1


@pytest.mark.parametrize(
    ("dtype", "words"),
    [
        ([], "no fields"),
        ([["a", "<i4"], ["a", "<i4"]], "two fields"),
        ([["a"]], "has the field"),
        ([["a", "<i4", [0]]], "has the field"),
        ([["a", "<i4", [1 << 40, 1 << 40]]], "has the field"),
        ([["a", "|O"]], "any length"),
        ([["a", "<q9"]], "no type"),
        ("|V0", "no value has"),
    ],
)
def test_records_that_make_no_sense(tmp_path, dtype, words):
    write_2(tmp_path / "a", dtype, np.zeros(4, "i4"), (4,))
    with pytest.raises((OSError, NotImplementedError), match=words):
        torchzarr.open(tmp_path / "a")
    nested = "<i4"
    for _ in range(40):
        nested = [["a", nested]]
    (tmp_path / "b").mkdir()
    write_2(tmp_path / "b/a", nested, np.zeros(4, "i4"), (4,))
    with pytest.raises(NotImplementedError, match="in each other"):
        torchzarr.open(tmp_path / "b/a")


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("name", ["int4", "int2", "uint4", "uint2"])
def test_writing_small_numbers(tmp_path, version, name):
    bits, is_signed = int(name[-1]), name.startswith("i")
    least, end = (-(2 ** (bits - 1)), 2 ** (bits - 1)) if is_signed else (0, 2**bits)
    values = np.random.default_rng(3).integers(least, end, (7, 9)).astype("i1" if is_signed else "u1")
    nested = {"chunk_shape": [1, 3], "codecs": [{"name": "bytes"}], "index_codecs": [{"name": "bytes"}]}
    nested["index_codecs"][0]["configuration"] = {"endian": "little"}
    nested = [{"name": "sharding_indexed", "configuration": nested}]
    for codecs in [None, "zstd", nested][:version]:
        options = {"fill_value": least} | ({"shards": (4, 6)} if version == 3 else {})
        array = torchzarr.create_array(
            tmp_path / "a", values, dtype=name, chunks=(2, 3), codecs=codecs, version=version, overwrite=True, **options
        )
        # Such a value is in the middle of a chunk with others.
        array[3, 4] = values[3, 4] = least
        array.append(values[:2])
        everything = np.concatenate([values, values[:2]])
        np.testing.assert_array_equal(torchzarr.open(tmp_path / "a")[:], everything)
        if is_signed:
            driver = "zarr3" if version == 3 else "zarr"
            store = {"driver": driver, "kvstore": {"driver": "file", "path": str(tmp_path / "a")}}
            theirs = tensorstore.open(store).result()
            assert theirs.dtype.name == name
            np.testing.assert_array_equal(theirs.read().result().astype("i1"), everything)
        with pytest.raises(ValueError, match=f"{end} is no {name}"):
            array[0, 0] = end
    # As others write them, the bits that a number does not have are 0.
    torchzarr.create_array(tmp_path / "b", np.array([end - 1, least], values.dtype), dtype=name, codecs=[])
    assert (tmp_path / "b/c/0").read_bytes() == bytes([end - 1, least % 2**bits])
