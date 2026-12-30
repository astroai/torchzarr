"""Everything that can happen to a chunk before it is written, as zarr-python and numcodecs do it."""

import numcodecs
import numpy as np
import pytest
import zarr
import zarr.codecs
import zarr.codecs.numcodecs as theirs
from numcodecs.checksum32 import CRC32, CRC32C, Adler32, JenkinsLookup3

import torchzarr

rng = np.random.default_rng(11)

FLOATS = ["<f2", "<f4", ">f4", "<f8", ">f8"]
INTEGERS = ["|i1", "|u1", "<i2", ">u2", "<i4", ">i4", "<u4", "<i8", ">u8"]


def numbers(dtype, shape):
    """Small numbers next to each other, of which all types of a test have a few."""
    dtype = np.dtype(dtype)
    walk = np.cumsum(rng.integers(-3, 4, int(np.prod(shape)))).reshape(shape)
    if dtype.kind == "b":
        return walk % 3 == 0
    if dtype.kind == "f":
        return (20 + walk / 8 + rng.random(shape)).astype(dtype)
    if dtype.kind == "c":
        return (walk + 1j * walk[::-1] / 4).astype(dtype)
    return (abs(walk) % 100).astype(dtype)


def shapes():
    shape = tuple(int(length) for length in rng.integers(1, 40, rng.integers(1, 4)))
    return shape, tuple(int(rng.integers(1, length + 6)) for length in shape)


def same(ours, theirs):
    theirs = np.asarray(theirs)
    np.testing.assert_array_equal(ours.numpy(), theirs.astype(theirs.dtype.newbyteorder("=")))


def compare(path, array, values):
    """Everything and a few parts, against what zarr-python reads."""
    array[...] = values
    whole = array[...]
    ours = torchzarr.open(path)["x"]
    assert ours.dtype == values.dtype.name
    same(ours[...], whole)
    for _ in range(3):
        starts = [int(rng.integers(0, length)) for length in values.shape]
        key = tuple(slice(start, None, int(rng.integers(1, 4))) for start in starts)
        same(ours[key], whole[key])


def version_2(path, dtype, filters, compressor=None, order="C", values=None):
    shape, chunks = shapes()
    if values is not None:
        shape, chunks = values.shape, tuple(max(1, length // 2) for length in values.shape)
    values = numbers(dtype, shape) if values is None else values
    group = zarr.open_group(path, mode="w", zarr_format=2)
    options = {"filters": filters or None, "compressors": compressor, "order": order}
    compare(path, group.create_array("x", shape=shape, dtype=dtype, chunks=chunks, **options), values)


def version_3(path, dtype, values=None, chunks=None, **options):
    if values is None:
        shape, chunks = shapes()
        values = numbers(dtype, shape)
    group = zarr.open_group(path, mode="w", zarr_format=3)
    chunks = chunks or values.shape
    compare(path, group.create_array("x", shape=values.shape, dtype=dtype, chunks=chunks, **options), values)


def filters_of(dtype):
    """Filters of numcodecs that take this type, some of which make another type of it."""
    dtype = np.dtype(dtype)
    order = dtype.str[0] if dtype.str[0] != "|" else "<"
    if dtype.kind == "f":
        digits = 3 if dtype.itemsize > 2 else 1
        if order == "<":
            yield numcodecs.BitRound(int(rng.integers(0, 11)))
        yield numcodecs.Quantize(digits, dtype)
        yield numcodecs.Quantize(digits, dtype, "<f8")
        yield numcodecs.FixedScaleOffset(offset=20, scale=10, dtype=dtype, astype=f"{order}i2")
        yield numcodecs.FixedScaleOffset(offset=1.5, scale=0.25, dtype=dtype)
        yield numcodecs.AsType(encode_dtype="<f4", decode_dtype=dtype)
        yield numcodecs.AsType(encode_dtype=">f2", decode_dtype=dtype)
        yield numcodecs.Delta(dtype)
        yield numcodecs.Delta(dtype, "<f8")
    elif dtype.kind == "b":
        yield numcodecs.PackBits()
        yield numcodecs.AsType(encode_dtype="<i4", decode_dtype=dtype)
    elif dtype.kind == "c":
        yield numcodecs.Delta(dtype)
        yield numcodecs.AsType(encode_dtype="<c16", decode_dtype=dtype)
    else:
        yield numcodecs.Delta(dtype)
        yield numcodecs.Delta(dtype, "<i4")
        if dtype.kind == "i":
            yield numcodecs.Delta(dtype, "<f8")
            yield numcodecs.FixedScaleOffset(offset=-1, scale=1, dtype=dtype)
        yield numcodecs.FixedScaleOffset(offset=2, scale=3, dtype=dtype, astype=">i4")
        yield numcodecs.AsType(encode_dtype=">i2", decode_dtype=dtype)
        yield numcodecs.AsType(encode_dtype="<f8", decode_dtype=dtype)


@pytest.mark.parametrize("dtype", [*FLOATS, *INTEGERS, "|b1", "<c8", ">c16"])
def test_filters_of_version_2(tmp_path, dtype):
    for i, step in enumerate(filters_of(dtype)):
        for order in "CF":
            compressor = [None, numcodecs.Zstd(1), numcodecs.Blosc()][i % 3]
            version_2(tmp_path / f"{i}{order}", dtype, [step], compressor, order)


def test_several_filters(tmp_path):
    """The next filter gets what the last one made, and codecs and checksums can stand among the filters."""
    scale = numcodecs.FixedScaleOffset(offset=20, scale=100, dtype="<f8", astype="<i4")
    delta = numcodecs.Delta("<i4", "<i2")
    chains = [
        [scale, delta],
        [scale, delta, numcodecs.Shuffle(2)],
        [scale, numcodecs.Zlib(1)],
        [scale, delta, numcodecs.Shuffle(2), numcodecs.Zstd(3), CRC32()],
        [CRC32C(), numcodecs.BZ2(1), Adler32()],
        [numcodecs.BitRound(7), delta.__class__("<i8")],
        [numcodecs.Quantize(2, "<f8"), numcodecs.BitRound(12)],
    ]
    for i, chain in enumerate(chains):
        for j, compressor in enumerate([None, numcodecs.Blosc("zstd"), numcodecs.LZMA()]):
            version_2(tmp_path / f"{i}{j}", "<f8", chain, compressor, "CF"[j % 2])


CHECKSUMS = [
    CRC32(),
    CRC32("end"),
    CRC32C(),
    CRC32C("start"),
    Adler32(),
    Adler32("end"),
    numcodecs.Fletcher32(),
    JenkinsLookup3(),
    JenkinsLookup3(initval=77),
]


@pytest.mark.parametrize("checksum", CHECKSUMS, ids=repr)
def test_checksums(tmp_path, checksum):
    for i in range(20):
        dtype = ["<f8", "|u1"][i % 2]
        if i % 3:
            version_2(tmp_path / f"{i}", dtype, None, checksum)
        else:
            version_2(tmp_path / f"{i}", dtype, [checksum], numcodecs.Zstd())
    version_2(tmp_path / "a", "|u1", None, checksum, values=numbers("|u1", (64, 9)))
    path = next(path for path in sorted((tmp_path / "a/x").iterdir()) if path.name == "0.0")
    good = path.read_bytes()
    for _ in range(40):
        bad = bytearray(good)
        bad[rng.integers(len(bad))] ^= 1 << rng.integers(8)
        path.write_bytes(bad)
        with pytest.raises(OSError, match="the checksum of a chunk is wrong"):
            torchzarr.open(tmp_path / "a")["x"][...]


@pytest.mark.parametrize(
    "codec",
    [
        numcodecs.LZMA(),
        numcodecs.LZMA(preset=9, check=1),
        numcodecs.LZMA(preset=0, check=0),
        numcodecs.LZMA(check=10),
        numcodecs.LZMA(format=2),
    ],
    ids=repr,
)
def test_lzma(tmp_path, codec):
    for i, dtype in enumerate(["<f4", ">i8", "|u1"]):
        version_2(tmp_path / f"{i}", dtype, None, codec)
    version_2(tmp_path / "large", "<f4", None, codec, values=numbers("<f4", (300, 400)))


def test_what_only_we_read(tmp_path):
    """The library numcodecs writes both, but it cannot unpack the first, and the second makes 0 of most numbers."""
    values = numbers("<u4", (300, 40))
    group = zarr.open_group(tmp_path, mode="w", zarr_format=2)
    lzma = numcodecs.LZMA(filters=[{"id": 3, "dist": 4}, {"id": 33, "preset": 1}])
    group.create_array("lzma", data=values, chunks=(100, 40), compressors=lzma, filters=None)
    group.create_array("delta", data=values, chunks=(100, 40), filters=numcodecs.Delta("<u4", "<f8"))
    ours = torchzarr.open(tmp_path)
    same(ours["lzma"][...], values)
    same(ours["delta"][...], values)


@pytest.mark.parametrize("dtype", ["<i2", "<u2", "<i4", "<u4", "<i8", "<u8", "<f2", "<f4", "<f8"])
def test_pcodec(tmp_path, dtype):
    for i, options in enumerate([{}, {"level": 2, "mode_spec": "classic"}, {"equal_pages_up_to": 300}]):
        version_2(tmp_path / f"2{i}", dtype, None, numcodecs.PCodec(**options))
        shape, chunks = shapes()
        filters = [zarr.codecs.TransposeCodec(order=tuple(range(len(shape)))[::-1])] if i else None
        serializer = theirs.PCodec(**({"level": 8} | options))
        extra = {"compressors": zarr.codecs.ZstdCodec() if i == 1 else None, "filters": filters}
        version_3(tmp_path / f"3{i}", dtype, numbers(dtype, shape), chunks, serializer=serializer, **extra)
    many = numbers(dtype, (700, 900))
    version_3(tmp_path / "large", dtype, many, (400, 900), serializer=theirs.PCodec(level=8), compressors=None)


@pytest.mark.parametrize("dtype", ["<i4", "<i8", "<f4", "<f8"])
def test_zfp(tmp_path, dtype):
    modes = [{"mode": 4, "tolerance": 0.01}, {"mode": 2, "rate": 11}, {"mode": 3, "precision": 18}]
    for i, mode in enumerate(modes if "f" in dtype else modes[1:]):
        for j in range(4):
            version_2(tmp_path / f"2{i}{j}", dtype, None, numcodecs.ZFPY(**mode))
            shape, chunks = shapes()
            options = {"serializer": theirs.ZFPY(**mode), "compressors": None}
            version_3(tmp_path / f"3{i}{j}", dtype, numbers(dtype, shape), chunks, **options)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", ["f2", "f4", "f8", "i2", "u4", "i8"])
def test_filters_of_version_3(tmp_path, dtype):
    is_float = dtype[0] == "f"
    chains = [
        [theirs.Delta(dtype=f"<{dtype}")],
        [theirs.Delta(dtype=f"<{dtype}", astype="<f8" if is_float else "<i8")],
        [theirs.FixedScaleOffset(offset=20, scale=4, dtype=f"<{dtype}", astype="<i4")],
        [theirs.FixedScaleOffset(offset=20, scale=2)],
        [theirs.AsType(encode_dtype="<f4", decode_dtype=f"<{dtype}")],
        [zarr.codecs.ScaleOffset(offset=0 if dtype[0] == "u" else 3, scale=2)],
    ]
    if is_float:
        chains += [
            [theirs.BitRound(keepbits=5)],
            [theirs.Quantize(digits=2, dtype=f"<{dtype}")],
            [theirs.BitRound(keepbits=5), theirs.Delta(dtype=f"<i{dtype[1]}")],
            [zarr.codecs.ScaleOffset(offset=0.5, scale=8.0), zarr.codecs.CastValue(data_type="int32")],
        ]
    for i, chain in enumerate(chains):
        for j in range(4):
            shape, chunks = shapes()
            order = zarr.codecs.TransposeCodec(order=tuple(int(axis) for axis in rng.permutation(len(shape))))
            filters = [chain, [order, *chain], [*chain, order], [*chain, order]][j]
            options = {
                "serializer": zarr.codecs.BytesCodec(endian=["little", "big"][j % 2]),
                "compressors": [None, zarr.codecs.ZstdCodec(), zarr.codecs.BloscCodec(typesize=1), None][j],
            }
            version_3(tmp_path / f"{i}{j}", dtype, numbers(dtype, shape), chunks, filters=filters, **options)


def test_packed_bits_of_version_3(tmp_path):
    shape, chunks = shapes()
    options = {"filters": [theirs.PackBits()], "compressors": zarr.codecs.ZstdCodec()}
    version_3(tmp_path, "bool", numbers("bool", shape), chunks, **options)


ROUNDINGS = ["nearest-even", "nearest-away", "towards-zero", "towards-positive", "towards-negative"]


@pytest.mark.parametrize("rounding", ROUNDINGS)
def test_values_that_were_cast(tmp_path, rounding):
    """What was cast is cast back by the same rules, so here both ways lose something."""
    pairs = [("f8", "float32"), ("f4", "float64"), ("f8", "int16"), ("i4", "float32"), ("i8", "float64")]
    pairs += [("f4", "float16"), ("i2", "uint8"), ("u8", "int64"), ("f2", "float64"), ("i8", "float16")]
    for i, (dtype, stored) in enumerate(pairs):
        for out_of_range in (None, "clamp", *(["wrap"] if "int" in stored else [])):
            values = numbers(dtype, (40, 30))
            if out_of_range:
                bits = rng.integers(0, 256, values.nbytes, dtype="u1").tobytes()
                values = np.frombuffer(bits, dtype).reshape(values.shape)
                values = np.where(np.isfinite(values), values, 0)
            elif dtype == "f8" and stored != "int16":
                values = values * 1e-3
            cast = zarr.codecs.CastValue(data_type=stored, rounding=rounding, out_of_range=out_of_range)
            path = tmp_path / f"{i}{out_of_range}"
            try:
                version_3(path, dtype, values, (16, 30), filters=[cast], compressors=None)
            except ValueError as error:
                # Not everything that was written comes back, and then nobody gives an answer.
                assert "out of range" in str(error) or "without scalar_map" in str(error)
                with pytest.raises(OSError, match="which cast_value should make of it"):
                    torchzarr.open(path)["x"][...]


def test_values_with_a_meaning(tmp_path):
    values = numbers("f8", (20, 20))
    values[3:5] = np.nan
    values[7, 3] = np.inf
    cast = zarr.codecs.CastValue(
        data_type="int16",
        scalar_map={"encode": [("NaN", -1), ("Infinity", -2)], "decode": [(-1, "NaN"), (-2, "Infinity")]},
    )
    version_3(tmp_path, "f8", values, (6, 7), filters=[cast])


def test_whole_numbers_that_do_not_come_out(tmp_path):
    """Three does not divide what was written with two, and nobody gets a number that is almost right."""
    path = tmp_path / "x/zarr.json"
    for scale, message in (("scale", "scale_offset gives something that is no int16"), ("offset", "no int16")):
        version_3(tmp_path, "i2", numbers("i2", (6, 6)), filters=[zarr.codecs.ScaleOffset(offset=1, scale=2)])
        text = path.read_text()
        old = '"scale": 2' if scale == "scale" else '"offset": 1'
        assert old in text
        path.write_text(text.replace(old, f'"{scale}": {3 if scale == "scale" else 32767}'))
        with pytest.raises(OSError, match=message):
            torchzarr.open(tmp_path)["x"][...]


def test_packed_twice(tmp_path):
    zstd, gzip, checksum = zarr.codecs.ZstdCodec(), zarr.codecs.GzipCodec(), zarr.codecs.Crc32cCodec()
    blosc = zarr.codecs.BloscCodec()
    chains = [[zstd, gzip], [checksum, zstd], [checksum, checksum], [blosc, checksum, gzip, checksum]]
    chains += [[theirs.Shuffle(elementsize=8), zstd, theirs.CRC32()], [theirs.LZMA(), theirs.Adler32()]]
    for i, chain in enumerate(chains):
        shape, chunks = shapes()
        version_3(tmp_path / f"{i}", "f8", numbers("f8", shape), chunks, compressors=chain)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("dtype", ["f4", "i8"])
def test_shards_with_other_steps(tmp_path, dtype):
    """Shards of shards, and shards after or before something else, are taken apart as a whole."""
    bytes_codec, zstd = zarr.codecs.BytesCodec(), zarr.codecs.ZstdCodec()
    order = zarr.codecs.TransposeCodec(order=(1, 0))
    plain = zarr.codecs.ShardingCodec(chunk_shape=(2, 3), codecs=[bytes_codec, zstd])
    big = zarr.codecs.ShardingCodec(
        chunk_shape=(2, 3), codecs=[order, zarr.codecs.BytesCodec(endian="big")], index_location="start"
    )
    options = [
        {"serializer": zarr.codecs.ShardingCodec(chunk_shape=(4, 6), codecs=[plain])},
        {"serializer": zarr.codecs.ShardingCodec(chunk_shape=(4, 6), codecs=[big, zstd])},
        {"serializer": zarr.codecs.ShardingCodec(chunk_shape=(4, 2)), "filters": [order]},
        {"serializer": plain, "compressors": [zstd]},
        {"serializer": big, "compressors": [zarr.codecs.Crc32cCodec()], "filters": [theirs.Delta(dtype=f"<{dtype}")]},
        {"serializer": plain, "filters": [zarr.codecs.CastValue(data_type="float64")]},
    ]
    for i, option in enumerate(options):
        for fill in (0, 5):
            group = zarr.open_group(tmp_path / f"{i}{fill}", mode="w")
            option = {"compressors": None} | option
            shape = {"shape": (30, 40), "chunks": (8, 12), "dtype": dtype, "fill_value": fill}
            array = group.create_array("x", **shape, **option)
            # Some of the chunks are not there, and some of the shards.
            array[3:14, 5:29] = numbers(dtype, (11, 24))
            ours = torchzarr.open(tmp_path / f"{i}{fill}")["x"]
            same(ours[...], array[...])
            same(ours[2:11:3, 7:], array[2:11:3, 7:])
