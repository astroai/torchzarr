# torchzarr

Arrays of [Zarr](https://zarr.dev), version 2 and 3, straight into tensors of PyTorch and JAX, and back into files: climate
and weather data, satellite images, microscopy, or anything else in chunks, on a disk or on a server. torchzarr is written
in Rust, and needs neither zarr-python nor NumPy.

```python
import torchzarr

store = torchzarr.open("weather.zarr")  # or "s3://…", "gs://…", "https://…"
store.arrays, store.groups, store.attributes
temperature = store["t2m"]  # nothing is read yet
temperature.shape, temperature.dtype, temperature.dimensions  # (64, 721, 1440), 'float32', ['time', 'lat', 'lon']

temperature[10:20, 300:400, 500:700]  # a tensor
temperature[[7, 3, 40]]  # some times, in any order

# Boxes from random places, as one batch
temperature.crops([[7, 90, 20], [3, 0, 512]], (128, 128))  # (2, 128, 128)

# The same times of several arrays, as a dict. A server is asked for all of them at once.
store.read(["t2m", "u10"], [7, 3, 40])

# Write
results = torchzarr.create("results.zarr")
frost = results.create_array("frost", temperature[:8] < 0, chunks=(1, 721, 1440), codecs="blosc")
frost[3, :100] = False
frost.append(temperature[8:10] < 0)
frost.shape  # (10, 721, 1440)
```

[The guide](docs/guide.md) has training, writing, servers, zip files, missing values, times, records, and JAX.

## Speed

Real files in the memory of the system, on 4 threads of a 2.1 GHz Xeon, next to zarr-python 3.5. The times are
milliseconds, from `python bench/run.py STORE`.

| | zarr-python | torchzarr |
| --- | ---: | ---: |
| ERA5, 64 hours of 721 × 1440 (Blosc with LZ4) | 111 | 23 |
| 16 random hours of it | 34 | 5.6 |
| 64 random crops of 128 × 128 | 184 | 8.2 |
| Sentinel-2, a band of 10980 × 10980 (Blosc with Zstandard) | 127 | 33 |
| a cutout of 256 × 256 | 5.5 | 0.3 |
| 64 random crops of 128 × 128 | 378 | 4.4 |

zarr-python has no function for crops, so it reads one after the other. From a server, most of the time is the way there
and back. What makes a difference there is that `read` and `crops` ask for everything at once.

## What it reads and writes

- Zarr 2 and 3, a group or a single array, with consolidated metadata or without, shards, also in each other, and chunks of
  different sizes (`rectilinear`)
- Blosc (LZ4, LZ4HC, Zstandard, zlib, BloscLZ), Zstandard, gzip, zlib, bzip2, LZ4, LZMA and pcodec, also one after the other
- The filters `delta`, `fixedscaleoffset`, `quantize`, `bitround`, `packbits`, `astype`, `shuffle`, `scale_offset` and
  `cast_value`, the checksums CRC32C, CRC32, Adler-32, Fletcher-32 and lookup3, other orders of the axes (`F`, `transpose`),
  and both orders of bytes
- Booleans, whole numbers, floats with 16, 32 and 64 bits and bfloat16, complex numbers, times and durations (as int64),
  texts and bytes (as lists), raw bytes, and records (as a dict with a tensor for each field)

It only reads zip files, zfp, and whole numbers with 2 or 4 bits. It does neither with Icechunk and the small floats of 8
bits and fewer. It says so in an error.

## What you can rely on

- Numbers never change silently. The tests compare them with zarr-python, for random arrays of all types, codecs and
  indices. Parts of ERA5, MUR SST, the National Water Model, CMIP6, GFS, ECMWF and Sentinel-2 were compared on their
  servers.
- A damaged file gives an error, or the numbers that are in it. A chunk without a file has the fill value, as Zarr wants
  it.
- If another program writes to a store on a disk, no chunk is a mix of two versions. On macOS and Windows, that needs a
  program that puts a new file in the place of the old one, as zarr-python does. Different chunks of one read can be from
  different versions.
- A write replaces every file as a whole, so nobody sees half of one, also if the program ends in between. Several threads
  and processes can write to the same chunk on a disk, or append to the same array, and nothing gets lost.
- On a server, the last one who writes a file wins, and nobody notices if others change what is open here.
- Stores and arrays can go to other processes, so that they work in a `DataLoader` with workers.

## Install

It is not on PyPI. `pip install .` needs Rust 1.89 and a compiler for C. `sh module/wheels.sh FOLDER` builds wheels for
Linux, macOS and Windows, for Python 3.11 and later. Stores on servers need `fsspec`, with `aiohttp` for `https://`, `s3fs`
for `s3://` or `gcsfs` for `gs://`.

## Rust

The crate `torchzarr` works without Python, see `src/lib.rs`. With the feature `python`, `torchzarr::python::register`
adds the classes to another extension module. The memory of the tensors, files, servers and threads come from
[bolide](https://github.com/astroai/bolide), of which all crates in a module have to name the same commit.

## Develop

    pip install maturin && maturin develop --release && pytest -n 4
    cargo clippy --workspace --all-targets --all-features -- -D warnings && cargo fmt --check && ruff check . && ruff format --check .
    python fuzz/seeds.py fuzz/corpus/store && cargo +nightly fuzz run store -- -max_len=20000 -rss_limit_mb=4000
    python module/licences.py    # writes LICENSE-CRATES, after Cargo.lock has changed
