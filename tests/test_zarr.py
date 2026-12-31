"""Zarr stores as zarr-python writes them."""

import json
import math
import time

import numcodecs
import numpy as np
import pytest
import torch
import zarr
import zarr.codecs

import torchzarr

rng = np.random.default_rng(7)

COMPRESSORS_2 = {
    "nothing": None,
    "blosc lz4": numcodecs.Blosc("lz4", 5, numcodecs.Blosc.SHUFFLE),
    "blosc lz4hc": numcodecs.Blosc("lz4hc", 9, numcodecs.Blosc.NOSHUFFLE),
    "blosc zstd": numcodecs.Blosc("zstd", 3, numcodecs.Blosc.BITSHUFFLE),
    "blosc zlib": numcodecs.Blosc("zlib", 3, numcodecs.Blosc.SHUFFLE, blocksize=1024),
    "blosc blosclz": numcodecs.Blosc("blosclz", 5, numcodecs.Blosc.SHUFFLE),
    "blosc stored": numcodecs.Blosc("lz4", 0),
    "zstd": numcodecs.Zstd(3),
    "gzip": numcodecs.GZip(3),
    "zlib": numcodecs.Zlib(3),
    "bz2": numcodecs.BZ2(3),
    "lz4": numcodecs.LZ4(1),
}
COMPRESSORS_3 = {
    "nothing": None,
    "blosc lz4": zarr.codecs.BloscCodec(cname="lz4", shuffle="shuffle"),
    "blosc zstd": zarr.codecs.BloscCodec(cname="zstd", shuffle="bitshuffle"),
    "zstd": zarr.codecs.ZstdCodec(level=3),
    "gzip": zarr.codecs.GzipCodec(level=3),
    "bz2": zarr.codecs.numcodecs.BZ2(level=3),
    "lz4": zarr.codecs.numcodecs.LZ4(acceleration=1),
}
CASES = [(2, name) for name in COMPRESSORS_2] + [(3, name) for name in COMPRESSORS_3]
TYPES = ["|b1", "|i1", "|u1", "<i2", ">i2", "<u2", "<i4", ">i4", "<u4", "<i8", "<u8", "<f4", ">f4", "<f8", ">f8", "<c8"]
TYPES += [">c8", "<c16", ">c16", "<f2", ">f2"]


def write(path, version, values, chunks, compressor, **options):
    """Write an array the way zarr-python does it, and return what that reads from it."""
    group = zarr.open_group(path, mode="a", zarr_format=version)
    if version == 3 and values.dtype.byteorder == ">":
        options["serializer"] = zarr.codecs.BytesCodec(endian="big")
        values = values.astype(values.dtype.newbyteorder("<"))
    array = group.create_array(
        "values",
        shape=values.shape,
        dtype=values.dtype,
        chunks=chunks,
        compressors=(COMPRESSORS_2 if version == 2 else COMPRESSORS_3)[compressor],
        **options,
    )
    array[...] = values
    return array


def numbers(dtype, shape):
    """Numbers that a compressor can do something with, but that differ from each other."""
    count = int(np.prod(shape))
    values = np.cumsum(rng.integers(-2, 3, 2 * count)).reshape(2, *shape)
    if np.dtype(dtype).kind == "b":
        return values[0] % 3 == 0
    if np.dtype(dtype).kind == "c":
        return (values[0] / 8 + 1j * values[1]).astype(dtype)
    return values[0].astype(dtype)


def section(shape):
    """A random part, as somebody would write it between brackets."""
    key = []
    for length in shape:
        start = int(rng.integers(0, length))
        stop = int(rng.integers(start, length + 1))
        choices = [start, slice(None), slice(start, stop), slice(start, stop, int(rng.integers(1, 9)))]
        key.append(choices[rng.integers(4)])
    return tuple(key)


def same(ours, theirs):
    assert isinstance(ours, torch.Tensor)
    theirs = np.asarray(theirs)
    theirs = theirs.astype(theirs.dtype.newbyteorder("="))
    assert ours.numpy().dtype == theirs.dtype
    np.testing.assert_array_equal(ours.numpy(), theirs)


@pytest.mark.parametrize(("version", "compressor"), CASES)
def test_all_types_and_random_parts(tmp_path, version, compressor):
    for i, dtype in enumerate(TYPES):
        shape = tuple(rng.integers(1, 40, 1 + i % 4))
        chunks = tuple(int(rng.integers(1, length + 6)) for length in shape)
        array = write(tmp_path / f"{i}.zarr", version, numbers(dtype, shape), chunks, compressor)
        variable = torchzarr.open(tmp_path / f"{i}.zarr")["values"]
        assert variable.shape == shape
        assert variable.dtype == np.dtype(dtype).name
        same(variable[...], array[...])
        for _ in range(12):
            key = section(shape)
            same(variable[key], array[key])


@pytest.mark.parametrize(("version", "compressor"), CASES)
def test_large_chunks(tmp_path, version, compressor):
    """Chunks with many blocks, of which some are not needed."""
    array = write(tmp_path / "a.zarr", version, numbers("<c8", (3, 700, 300, 2)), (2, 512, 300, 2), compressor)
    variable = torchzarr.open(tmp_path / "a.zarr")["values"]
    for key in [..., (0, slice(100, 103)), (slice(None), 5, slice(None, None, 7), 1), (2, slice(600, None), 299)]:
        for threads in (1, 4):
            section = key if isinstance(key, tuple) else (key,)
            same(variable.read(section, threads=threads), array[key])


@pytest.mark.parametrize("compressor", ["nothing", "blosc lz4", "zstd"])
@pytest.mark.parametrize("chunks", [(2, 900, 7, 1), (6, 900, 40, 1)], ids=["small", "large"])
def test_values_from_several_chunks(tmp_path, chunks, compressor):
    """Every polarization has its own chunks, so what is next to each other in the result comes from several of them."""
    values = numbers("<c8", (6, 900, 40, 5))
    # Nobody writes chunks without a value.
    values[:, :, 7:14, 1] = values[:2, :, :, 2:4] = values[..., 4] = 0
    write(tmp_path / "a.zarr", 3, values, chunks, compressor)
    variable = torchzarr.open(tmp_path / "a.zarr")["values"]
    for threads in (1, 4, 100):
        same(variable.read(threads=threads), values)
        for _ in range(6):
            key = section(values.shape)
            same(variable.read(key, threads=threads), values[key])


def random_codecs(shape):
    """Any order of the axes, any compressor, and maybe a checksum."""
    order = tuple(int(axis) for axis in rng.permutation(len(shape)))
    compressor = list(COMPRESSORS_3.values())[rng.integers(len(COMPRESSORS_3))]
    checksum = [zarr.codecs.Crc32cCodec()] if rng.integers(2) else []
    return {
        "filters": [zarr.codecs.TransposeCodec(order=order)] if rng.integers(2) else None,
        "compressors": [*([compressor] if compressor else []), *checksum] or None,
    }


@pytest.mark.parametrize("has_shards", [False, True])
def test_shards_checksums_and_other_orders(tmp_path, has_shards):
    for i, dtype in enumerate(TYPES * 3):
        shape = tuple(int(length) for length in rng.integers(1, 40, 1 + i % 4))
        chunks = tuple(int(rng.integers(1, length + 6)) for length in shape)
        options = random_codecs(shape)
        values = numbers(dtype, shape)
        is_big = values.dtype.byteorder == ">"
        plain = zarr.codecs.BytesCodec(endian="big" if is_big else "little")
        options["serializer"] = plain
        if has_shards:
            order = ["little", "big"][rng.integers(2)]
            checksum = [zarr.codecs.Crc32cCodec()] if rng.integers(2) else []
            options["serializer"] = zarr.codecs.ShardingCodec(
                chunk_shape=chunks,
                codecs=[*(options["filters"] or []), plain, *(options["compressors"] or [])],
                index_codecs=[zarr.codecs.BytesCodec(endian=order), *checksum],
                index_location=["start", "end"][rng.integers(2)],
            )
            chunks = tuple(int(chunk * rng.integers(1, 5)) for chunk in chunks)
            options["filters"] = options["compressors"] = None
        values = values.astype(values.dtype.newbyteorder("="))
        group = zarr.open_group(tmp_path / f"{i}.zarr", mode="w")
        array = group.create_array("values", shape=shape, dtype=values.dtype, chunks=chunks, **options)
        # Not every chunk is there.
        written = section(shape)
        array[written] = values[written]
        variable = torchzarr.open(tmp_path / f"{i}.zarr")["values"]
        same(variable[...], array[...])
        for threads in (1, 4) * 5:
            key = section(shape)
            same(variable.read(key, threads=threads), array[key])


@pytest.mark.parametrize("version", [2, 3])
def test_sorted_bytes(tmp_path, version):
    """The filter shuffle of numcodecs, for numbers of the right size and of others, before a codec or alone."""
    for i in range(60):
        shape = tuple(int(length) for length in rng.integers(1, 40, 1 + i % 3))
        chunks = tuple(int(rng.integers(1, length + 6)) for length in shape)
        dtype = np.dtype(TYPES[i % len(TYPES)]).newbyteorder("<")
        size = [dtype.itemsize, 1, dtype.itemsize * int(np.prod(chunks))][rng.integers(3)]
        names = list(COMPRESSORS_2 if version == 2 else COMPRESSORS_3)
        compressor = (COMPRESSORS_2 if version == 2 else COMPRESSORS_3)[names[i % len(names)]]
        if version == 2:
            options = {"filters": [numcodecs.Shuffle(size)], "compressors": compressor, "order": "CF"[i % 2]}
        else:
            shuffle = zarr.codecs.numcodecs.Shuffle(elementsize=size)
            options = {"compressors": [shuffle, *([compressor] if compressor else [])]}
        group = zarr.open_group(tmp_path / f"{i}.zarr", mode="w", zarr_format=version)
        array = group.create_array("values", shape=shape, dtype=dtype, chunks=chunks, **options)
        array[...] = numbers(dtype, shape)
        variable = torchzarr.open(tmp_path / f"{i}.zarr")["values"]
        same(variable[...], array[...])
        key = section(shape)
        same(variable.read(key), array[key])


def test_other_order_of_version_2(tmp_path):
    values = numbers("<c8", (7, 30, 20, 4))
    write(tmp_path / "a.zarr", 2, values, (3, 30, 8, 4), "blosc lz4", order="F")
    variable = torchzarr.open(tmp_path / "a.zarr")["values"]
    for key in [(...,), *(section(values.shape) for _ in range(20))]:
        same(variable[key], values[key])


@pytest.mark.parametrize("compressor", ["nothing", "blosc lz4", "zstd"])
def test_large_shards(tmp_path, compressor):
    """Shards of some megabytes, which nobody reads as a whole for a few rows, and whose tables stay."""
    values = numbers("<f4", (64, 500, 128))
    write(tmp_path / "a.zarr", 3, values, (4, 100, 128), compressor, shards=(32, 500, 128))
    array = torchzarr.open(tmp_path / "a.zarr")["values"]
    for wait in (0, 3.1):
        time.sleep(wait)
        same(array[...], values)
        for _ in range(40):
            key = section(values.shape)
            same(array[key], values[key])
    zarr.open_group(tmp_path / "a.zarr")["values"][...] = -values
    same(array[...], -values)


def test_text_in_shards(tmp_path):
    text = np.array([f"{'long ' * (i % 7)}antenna {i}" for i in range(50)])
    codecs = [zarr.codecs.ZstdCodec(), zarr.codecs.Crc32cCodec()]
    group = zarr.open_group(tmp_path, mode="w")
    group.create_array("letters", data=text, chunks=(6,), shards=(24,), compressors=codecs)
    array = group.create_array("text", shape=50, dtype=str, chunks=(6,), shards=(24,), compressors=codecs)
    array[:30] = text[:30]
    ours = torchzarr.open(tmp_path)
    assert ours["letters"][...] == text.tolist()
    assert ours["text"][...] == text[:30].tolist() + [""] * 20
    # Several axes, and chunks that reach over their ends.
    values = np.array([[f"{i} {'and ' * (j % 3)}{j}" for j in range(7)] for i in range(11)], object)
    array = group.create_array("grid", shape=(11, 7), dtype=str, chunks=(2, 3), shards=(6, 6), compressors=codecs)
    array[...] = values
    assert ours["grid"][...] == values.tolist()


@pytest.mark.parametrize("has_shards", [False, True])
def test_wrong_checksums(tmp_path, has_shards):
    options = {"shards": (40, 10)} if has_shards else {}
    group = zarr.open_group(tmp_path, mode="w")
    array = group.create_array(
        "a", shape=(40, 10), chunks=(10, 10), dtype="f4", compressors=zarr.codecs.Crc32cCodec(), **options
    )
    array[...] = numbers("f4", (40, 10))
    path = tmp_path / "a" / "c" / "0" / "0"
    good = path.read_bytes()
    ours = torchzarr.open(tmp_path)["a"]
    for _ in range(50):
        bad = bytearray(good)
        # Byte 404 and all others behind it are of other chunks, or of the table.
        bad[rng.integers(404)] ^= 1 << rng.integers(8)
        path.write_bytes(bad)
        with pytest.raises(OSError, match="the checksum of a chunk is wrong"):
            ours[3]
        if has_shards:
            bad = bytearray(good)
            bad[rng.integers(len(good) - 68, len(good))] ^= 1 << rng.integers(8)
            path.write_bytes(bad)
            with pytest.raises(OSError, match="the checksum of a chunk is wrong"):
                ours[3]


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("fill", [0, 1.5, np.nan, np.inf, -np.inf])
def test_chunks_that_nobody_wrote(tmp_path, version, fill):
    for dtype in ("<f4", ">f8", "<c8"):
        path = tmp_path / f"{np.dtype(dtype).name}.zarr"
        serializer = {"serializer": zarr.codecs.BytesCodec(endian="big")} if (version, dtype) == (3, ">f8") else {}
        group = zarr.open_group(path, mode="w", zarr_format=version)
        dtype = np.dtype(dtype).newbyteorder("<") if serializer else np.dtype(dtype)
        array = group.create_array("values", shape=(9, 9), dtype=dtype, chunks=(2, 4), fill_value=fill, **serializer)
        array[3:5, 2:7] = 3
        same(torchzarr.open(path)["values"][...], array[...])


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("chunks", [(2, 1 << 40), (1 << 40, 1), (1 << 20, 1 << 20)])
def test_chunks_that_are_larger_than_the_array(tmp_path, version, chunks):
    """Memory is only for what the array has, and a chunk that is not there takes none."""
    group = zarr.open_group(tmp_path / "a.zarr", mode="w", zarr_format=version)
    group.create_array("values", shape=(6, 40), dtype="<f8", chunks=chunks, fill_value=3.5)
    values = torchzarr.open(tmp_path / "a.zarr")["values"]
    same(values.read(), np.full((6, 40), 3.5))
    same(values.read((slice(1, 5), slice(3, 30, 4))), np.full((4, 7), 3.5))


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("separator", [".", "/"])
@pytest.mark.parametrize("name", ["default", "v2"])
def test_names_of_chunks(tmp_path, version, name, separator):
    if (version, name) == (2, "default"):
        pytest.skip("version 2 has no such names")
    keys = {"name": name, "separator": separator}
    values = numbers("<f4", (5, 6))
    array = write(tmp_path, version, values, (2, 3), "zstd", chunk_key_encoding=keys)
    same(torchzarr.open(tmp_path)["values"][...], array[...])


@pytest.mark.parametrize("version", [2, 3])
def test_no_axes_and_empty_axes(tmp_path, version):
    group = zarr.open_group(tmp_path, mode="w", zarr_format=version)
    group.create_array("one", shape=(), dtype="f8")[...] = 2.5
    group.create_array("none", shape=(0, 4), dtype="f4", chunks=(1, 4))
    ours = torchzarr.open(tmp_path)
    assert ours["one"][...].item() == 2.5
    assert ours["one"][...].shape == ()
    assert ours["none"][...].shape == (0, 4)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("version", [2, 3])
def test_text_attributes_and_groups(tmp_path, version):
    group = zarr.open_group(tmp_path, mode="w", zarr_format=version)
    texts = ["XX", "", "héllo", "a longer name"]
    for name, dtype in {"letters": "<U13", "other": ">U20", "any": str, "bytes": "S20"}.items():
        values = np.array(texts if name != "bytes" else [text.encode() for text in texts], dtype=dtype)
        array = group.create_array(name, shape=(4,), dtype=values.dtype if dtype is not str else str, chunks=(3,))
        array[...] = values
        variable = torchzarr.open(tmp_path)[name]
        assert variable.dtype == "str"
        assert variable[...] == texts
        assert variable[1:3] == texts[1:3]
        assert variable[-1] == texts[-1]
    attributes = {"a": [1, 2.5, None, True, "x"], "b": {"c": {"d": -1}, "e": 2**63}}
    inner = group.create_group("inner/deep", attributes=attributes)
    options = {"dimension_names": ["time", "row"]} if version == 3 else {}
    array = inner.create_array("x", shape=(2, 3), dtype="i4", attributes={"units": "s"}, **options)
    if version == 2:
        array.attrs["_ARRAY_DIMENSIONS"] = ["time", "row"]
    ours = torchzarr.open(tmp_path)
    assert ours.groups == ["inner"]
    assert ours.arrays == ["any", "bytes", "letters", "other"]
    assert ours["inner/deep"].attributes == attributes
    assert ours["inner"]["deep"]["x"].dimensions == ["time", "row"]
    assert ours["inner/deep/x"].attributes["units"] == "s"
    assert "inner/deep/y" not in ours
    for name in ("y", "../x", "/etc"):
        with pytest.raises(KeyError):
            ours[name]


def test_out_and_libraries(tmp_path):
    array = write(tmp_path, 3, numbers("<f4", (7, 5)), (3, 5), "blosc lz4")
    variable = torchzarr.open(tmp_path)["values"]
    out = torch.empty(2, 5)
    assert variable.read(slice(1, 3), out=out) is out
    same(out, array[1:3])
    np.testing.assert_array_equal(np.asarray(variable.read(library="jax")), array[...])
    assert variable.read(device="meta").device.type == "meta"
    with pytest.raises(ValueError, match="out is a tensor of"):
        variable.read(out=out)
    with pytest.raises(IndexError):
        variable[7]


CODECS = [
    ([{"name": "bytes"}, {"name": "packjpeg"}], "written with packjpeg, which this version does not read"),
    ([{"name": "packjpeg"}, {"name": "bytes"}], "written with packjpeg, which this version does not read"),
    ([{}], "written with something without a name"),
    ([], "nothing says how chunks become bytes"),
    ([{"name": "zstd"}, {"name": "bytes"}], "nothing says how chunks become bytes before zstd comes"),
    ([{"name": "bytes"}, {"name": "zstd"}, {"name": "transpose"}], "chunks have become bytes before transpose comes"),
    ([{"name": "bytes"}, {"name": "bytes"}], "chunks have become bytes before bytes comes"),
    ([{"name": "transpose", "configuration": {"order": [0, 0]}}, "bytes"], "the axes of a chunk have the order"),
    ([{"name": "numcodecs.delta"}, "bytes"], None),
    ([{"name": "numcodecs.delta", "configuration": {"dtype": "<U4"}}, "bytes"], "which are no numbers"),
    ([{"name": "numcodecs.delta", "configuration": {"dtype": "<c16"}}, "bytes"], "a chunk has 8 bytes"),
    ([{"name": "numcodecs.quantize", "configuration": {"digits": 2, "dtype": "i4"}}, "bytes"], "makes int32 of int32"),
    ([{"name": "numcodecs.fixedscaleoffset", "configuration": {"scale": 1}}, "bytes"], "has the offset None"),
    ([{"name": "scale_offset", "configuration": {"scale": "x"}}, "bytes"], "is no float32"),
    ([{"name": "cast_value", "configuration": {"data_type": "int7"}}, "bytes"], 'there is no type "int7"'),
    ([{"name": "cast_value", "configuration": {"data_type": "int8", "rounding": "up"}}, "bytes"], "how to round"),
    (["bytes", {"name": "crc32c", "configuration": {"location": "middle"}}], "a checksum is at the middle"),
    (["bytes", {"name": "numcodecs.lzma", "configuration": {"format": 3}}], "without its head"),
]


@pytest.mark.parametrize(("codecs", "message"), CODECS)
def test_steps_that_nobody_knows(tmp_path, codecs, message):
    path = tmp_path / "x/c/0/0"
    if message is None:
        # A filter without a type is for that of the array.
        same(describe(tmp_path, 3, codecs=codecs)[...], np.zeros((2, 2), "f4"))
        return
    with pytest.raises((NotImplementedError, OSError), match=message):
        array = describe(tmp_path, 3, codecs=codecs)
        path.parent.mkdir(parents=True)
        path.write_bytes(bytes(8))
        array[...]


def test_blocks_that_stay(tmp_path):
    """Blocks that somebody wants again come from memory, and always from the file as it is now."""
    values = numbers("<f4", (300, 50, 40))
    names = ["blosc lz4", "zstd", "gzip", "nothing"]
    for i, name in enumerate(names):
        write(tmp_path / f"{i}.zarr", 3, values, (200, 50, 16), name)
    write(tmp_path / "small.zarr", 2, values, (200, 50, 16), "blosc zlib")
    stores = [tmp_path / f"{i}.zarr" for i in range(len(names))] + [tmp_path / "small.zarr"]
    # Until then, another change of these files could go unnoticed.
    time.sleep(3.1)
    arrays = [torchzarr.open(store)["values"] for store in stores]
    for limit in (1 << 28, 1 << 20, 0):
        torchzarr.keep_unpacked(limit)
        for _ in range(60):
            key = section(values.shape)
            for array in arrays:
                same(array[key], values[key])
    torchzarr.keep_unpacked(1 << 28)
    for _ in range(3):
        same(arrays[1][5:7], values[5:7])
    # Another program writes the first chunks again.
    zarr.open_group(stores[1])["values"][:200] = -values[:200]
    for _ in range(3):
        same(arrays[1][5:7], -values[5:7])
    same(arrays[1][195:205], np.concatenate([-values[195:200], values[200:205]]))


def describe(path, version, **changes):
    """Make a store of one array without chunks, whose description has these changes."""
    zarr.open_group(path, mode="w", zarr_format=version).create_array("x", shape=(2, 2), dtype="f4", chunks=(1, 2))
    path = path / "x" / (".zarray" if version == 2 else "zarr.json")
    path.write_text(json.dumps(json.loads(path.read_text()) | changes))
    return torchzarr.open(path.parent.parent)["x"]


FILLS = [
    (2, "<i4", 7.0, 7),
    (2, ">i2", -3.0, -3),
    (2, "|b1", True, True),
    (2, "|b1", 0, False),
    (2, "<u8", 2**64 - 1, 2**64 - 1),
    (2, "<f4", None, 0),
    (2, "<c8", [1, "-Infinity"], complex(1, -np.inf)),
    (2, "<c16", 2.5, 2.5),
    (3, "float32", "0x7fc00001", np.nan),
    (3, "float32", "0x40490fdb", np.float32(np.pi)),
    (3, "float64", "0x400921fb54442d18", np.pi),
    (3, "float16", "0x7e01", np.nan),
    (3, "float16", 0.1, np.float16(0.1)),
    (3, "uint8", 255, 255),
    (3, "int64", -(2**63), -(2**63)),
    (3, "complex128", ["NaN", "0x3ff0000000000000"], complex(np.nan, 1)),
    # As some programs write them, and Python reads them.
    (2, ">u2", "7", 7),
    (2, "<f4", "-1.5", -1.5),
    (2, "<f4", math.nan, np.nan),
    (3, "float32", -math.inf, -np.inf),
    (2, "<c8", [math.nan, 1.5], complex(np.nan, 1.5)),
]


@pytest.mark.parametrize(("version", "dtype", "fill", "value"), FILLS)
def test_values_of_chunks_that_nobody_wrote(tmp_path, version, dtype, fill, value):
    variable = describe(tmp_path, version, **{"dtype" if version == 2 else "data_type": dtype}, fill_value=fill)
    same(variable[...], np.full((2, 2), value, np.dtype(dtype).newbyteorder("=")))


@pytest.mark.parametrize(
    ("version", "changes", "message"),
    [
        (2, {"dtype": "<i4", "fill_value": 7.5}, "the value 7.5 of empty chunks is no int32"),
        (2, {"dtype": "|u1", "fill_value": 256}, "the value 256 of empty chunks is no uint8"),
        (2, {"dtype": "|u1", "fill_value": "7.5"}, "of empty chunks is no uint8"),
        (2, {"dtype": "|b1", "fill_value": "0"}, 'the value "0" of empty chunks is no bool'),
        (2, {"dtype": "<i8", "fill_value": 1e300}, "of empty chunks is no int64"),
        (2, {"dtype": "<U4", "fill_value": "nothing"}, 'empty text is "nothing"'),
        (2, {"dtype": "<f16"}, 'there is no type "<f16"'),
        (2, {"dtype": "=f4"}, 'there is no type "=f4"'),
        (2, {"dtype": "é"}, 'there is no type "é"'),
        (2, {"dtype": "<M9[ns]"}, "there is no type"),
        (2, {"dtype": [["a", "<f4"]], "fill_value": 7}, "empty records of 4 bytes are 7"),
        (2, {"dtype": 5}, "there is no type 5"),
        (2, {"dtype": "|O"}, "objects of Python"),
        (2, {"chunks": [1, 0]}, r"chunks of \[1, 0\] do not fill \[2, 2\]"),
        (2, {"chunks": [2]}, r"chunks of \[2\] do not fill \[2, 2\]"),
        (2, {"shape": [2**40, 2**40]}, "no array has"),
        (3, {"fill_value": "0x1ffffffff"}, "of empty chunks is no float32"),
        (3, {"fill_value": "nan"}, "of empty chunks is no float32"),
        (3, {"data_type": "float16", "fill_value": "0x12345"}, "of empty chunks is no float16"),
        (3, {"data_type": "float8_e4m3fn"}, 'there is no type "float8_e4m3fn"'),
        (3, {"data_type": {"name": "fixed_length_utf32"}}, "text needs a length"),
        (3, {"chunk_grid": {"name": "other"}}, "the chunks lie in the grid"),
        (3, {"storage_transformers": [{"name": "other"}]}, "chunks are stored in a way of their own"),
        (3, {"chunk_key_encoding": {"name": "other"}}, "the files of chunks have other names"),
        (3, {"chunk_key_encoding": None}, "the files of chunks have other names"),
        (3, {"other": {"must_understand": True}}, 'has "other", which this version does not know'),
        (3, {"other": 5}, 'has "other", which this version does not know'),
    ],
)
def test_descriptions_that_make_no_sense(tmp_path, version, changes, message):
    with pytest.raises((NotImplementedError, OSError), match=message):
        describe(tmp_path, version, **changes)[...]
