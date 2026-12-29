"""Small arrays to begin with: `python fuzz/seeds.py FOLDER`."""

import pathlib
import struct
import sys
import tempfile
import warnings

import numcodecs
import numpy as np
import zarr
import zarr.codecs as codecs

warnings.simplefilter("ignore")
folder = pathlib.Path(sys.argv[1])
folder.mkdir(parents=True, exist_ok=True)
numbers = np.cumsum(np.random.default_rng(0).integers(-3, 4, 12 * 10)).reshape(12, 10)
WAYS = {
    2: {
        "plain": {"compressors": None},
        "blosc": {"compressors": numcodecs.Blosc("lz4", blocksize=64)},
        "blosc_zstd": {"compressors": numcodecs.Blosc("zstd", shuffle=2)},
        "zlib": {"compressors": numcodecs.Zlib(), "order": "F"},
        "lz4": {"compressors": numcodecs.LZ4(), "filters": [numcodecs.Shuffle(1)]},
        "bz2": {"compressors": numcodecs.BZ2()},
    },
    3: {
        "plain": {"compressors": None, "serializer": codecs.BytesCodec(endian="big")},
        "blosc": {"compressors": codecs.BloscCodec()},
        "zstd": {"compressors": [codecs.ZstdCodec(), codecs.Crc32cCodec()]},
        "order": {"filters": codecs.TransposeCodec(order=(1, 0)), "compressors": codecs.GzipCodec()},
        "shards": {"shards": (12, 10), "compressors": codecs.ZstdCodec()},
        "shards_plain": {"shards": (6, 20), "compressors": None},
    },
}
with tempfile.TemporaryDirectory() as place:
    for version, ways in WAYS.items():
        for name, options in ways.items():
            for dtype in ("i4", "f8", "c8", "?", "<U3", "M8[s]"):
                path = pathlib.Path(place, f"{version}_{name}_{dtype.strip('<?')}")
                values = numbers.astype("i8").astype(dtype) if dtype == "M8[s]" else numbers.astype(dtype)
                zarr.create_array(path, data=values, chunks=(6, 5), zarr_format=version, **options)
                about = [path / file for file in ("zarr.json", ".zarray", ".zattrs")]
                chunks = sorted(file for file in path.rglob("*") if file.is_file() and file not in about)
                files = [file.read_bytes() if file.exists() else b"" for file in about + chunks]
                (folder / path.name).write_bytes(b"".join(struct.pack("<H", len(file)) + file for file in files))
        path = pathlib.Path(place, f"{version}_text")
        array = zarr.create_array(path, shape=(7,), dtype=str, chunks=(3,), zarr_format=version)
        array[:5] = np.array(["a", "bc", "", "é", "long " * 5], object)
        files = [path / "zarr.json", path / ".zarray", path / ".zattrs", *sorted(path.rglob("[0-9]"))]
        files = [file.read_bytes() if file.exists() else b"" for file in files]
        (folder / path.name).write_bytes(b"".join(struct.pack("<H", len(file)) + file for file in files))
