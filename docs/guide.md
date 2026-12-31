# Guide

The examples use a small forecast with the arrays `t2m`, `u10` and `sst`, all with the axes time, latitude and longitude.

## Open

```python
import torchzarr

store = torchzarr.open("weather.zarr")
store.keys()  # ['sst', 't2m', 'time', 'u10']
"t2m" in store  # True
t2m = store["t2m"]  # store["group/array"] for something further down
t2m.chunks, t2m.shards, t2m.fill_value, t2m.attributes
alone = torchzarr.open("weather.zarr/t2m")  # an array on its own
```

`torchzarr.open` takes a path, an address, a mapping of fsspec, a `UPath`, and any store, group or array of zarr-python.
Stores of [Icechunk](#icechunk) open in the same way.

If the chunks do not all have the same size, `chunks` has a tuple for each axis with the length of every chunk, as in Dask.
If they are in shards, `shards` has that.

## Index

An index has a number, a slice or an ellipsis for each axis, and one of them can be a list, a tensor or a mask:

```python
import torch

t2m[0]  # the first time
t2m[..., 5]  # the last axis
t2m[2:8:2, :, [0, 5, 9]]  # three longitudes
t2m[torch.rand(len(t2m)) < 0.5]  # about half of the times
t2m.read((slice(0, 4), 10), threads=2)  # the same as t2m[0:4, 10], with options
```

The result is what NumPy and PyTorch give for the same index. Where these move an axis to the front, which is with a slice
between a number and a list, there is an error. Slices do not go backwards, as in PyTorch.

A read unpacks each chunk that it touches, or for Blosc only the blocks. So the shape of the chunks decides what is quick.
Chunks that are wanted a second time stay in memory, up to 256 MB for the process. `torchzarr.keep_unpacked(bytes)`
changes that.

## Train

`store.read` gives the same part of several arrays, and `crops` many boxes of the same size:

```python
class Forecasts(torch.utils.data.Dataset):
    """Pairs of a time and the next one, from random places."""

    def __init__(self, path):
        self.store = torchzarr.open(path)

    def __len__(self):
        return self.store["t2m"].shape[0] - 1

    def __getitems__(self, times):
        lat, lon = torch.randint(0, 24, (2, len(times)))
        now = torch.stack([torch.tensor(times), lat, lon], 1)
        then = now + torch.tensor([1, 0, 0])
        both = self.store["t2m"].crops(torch.cat([now, then]), (16, 16))
        return both.view(2, len(times), 16, 16)


loader = torch.utils.data.DataLoader(
    Forecasts("weather.zarr"), batch_size=8, shuffle=True, num_workers=2, collate_fn=lambda batch: batch
)
for now, then in loader:
    break
```

A loader that asks for whole batches (`__getitems__`) is much quicker than one that asks for one sample after the other,
because boxes from the same chunk are unpacked together, and a server gets all questions at once.

`crops(starts, size)` has one row of `starts` for each box. If a row has more numbers than `size`, the first ones are single
places, as the time above. Axes behind them are read whole.

For a GPU, give the device to `open` or to a read. The numbers go through pinned memory, and the GPU gets one piece while
the next one is unpacked:

```py
store = torchzarr.open("weather.zarr", device="cuda")
batch = store["t2m"][:32]
```

`out=` fills a tensor in the memory of the CPU that is there already:

```python
batch = torch.empty(4, *t2m.shape[1:])
t2m.read(slice(0, 4), out=batch)
```

## Write

`torchzarr.create` makes a new group, and `create_array` an array in it, from a tensor or from a shape and a type:

```python
results = torchzarr.create("results.zarr", attributes={"model": "small"})
warm = results.create_array("warm", t2m[:4] > 0, chunks=(1, 40, 50), dimensions=["time", "lat", "lon"])
warm[0, 5:10] = False  # any index that reads can write as well
warm[1:3] = torch.rand(2, 40, 50) > 0.5
warm.update_attributes({"about": "where it is warm"})

loss = results.create_array("runs/first/loss", shape=0, dtype="float32", chunks=1000)
loss.append(torch.rand(10))
loss.append(torch.rand(10))
loss.shape  # (20,)

results = torchzarr.open("results.zarr", mode="r+")  # without a mode, nothing can be changed
del results["warm"]
```

- `chunks` are at most 4 MiB if you say nothing. `shards` puts several chunks into each file, which is good for servers and
  for disks with many users.
- Every file is written as a whole. To change a part of a chunk, or of a shard, all of it is read, unpacked and packed again.
  So it is quickest to write whole chunks, and to append as many rows as a chunk has.
- Threads and processes can write to the same array on a disk at the same time, also to the same chunk. Those who append
  wait for each other. An array that is open somewhere else has its old shape until it is opened again.
- Chunks with nothing but the `fill_value` have no file.
- `resize` gives an array another shape. What is outside of that is gone.
- `results.consolidate()` writes all descriptions into one file, which makes it quicker to open a store on a server. After
  other changes of arrays, attributes or names, it has to be done again, as with zarr-python.

`codecs` says what happens to a chunk, one after the other. That is Zstandard if you say nothing, and nothing for an empty
list. Each is a name, a dict as in the files, or an object of zarr-python or numcodecs:

```python
some = t2m[:4]
results.create_array("quick", some, codecs="blosc")
bits = {"name": "bitround", "configuration": {"keepbits": 10}}  # 3 decimal digits stay
results.create_array("rounded", some, codecs=[bits, "zstd"])
steps = {"name": "fixedscaleoffset", "configuration": {"offset": -10, "scale": 100, "dtype": "f4", "astype": "i2"}}
results.create_array("integers", some, codecs=[steps, "delta", "shuffle", "gzip"])
```

These filters lose digits on purpose, and nothing that reads the array can tell how many. In files of version 3, all but
those of Zarr itself have names such as `numcodecs.bitround`, which zarr-python knows.

Lists for the axes in `chunks`, or in `shards`, make files of different sizes. zarr-python 3.5 reads them only after
`zarr.config.set({"array.rectilinear_chunks": True})`:

```python
days = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
year = results.create_array("year", shape=(365, 40, 50), dtype="float32", chunks=[days, 40, 50])
year[31:59] = 1.5  # one file, for February
```

## Missing values, scales and times

The numbers are those in the file. Nothing is applied, but the attributes say what they mean. Most stores of xarray follow
the CF conventions:

```python
sst = store["sst"]  # int16, with scale_factor and add_offset
raw = sst[0]
about = sst.attributes
kelvin = raw * about["scale_factor"] + about["add_offset"]
kelvin[raw == sst.fill_value] = float("nan")
```

`fill_value` is what chunks have that nobody wrote. In version 3, xarray writes a `_FillValue` of its own into the
attributes, which can be another one.

Times are mostly whole numbers with a unit in the attributes, such as `hours since 1900-01-01`. If the type is a time of
NumPy, `time_type` says which, and the numbers are int64:

```python
time = store["time"]
time.dtype, time.time_type, time.attributes.get("units")
```

## Records, text and bytes

Every field of an array of records is an array of its own. A read of all of them gives a dict, and a dict makes records:

```python
stars = {"ra": torch.rand(100, dtype=torch.float64), "flux": torch.rand(100)}
catalogue = results.create_array("stars", stars)
catalogue.fields  # ['ra', 'flux']
catalogue["flux"][10:20]  # a tensor
catalogue[10:20]["ra"]
```

Text and bytes of any length come as lists of Python, and `store.create_array("names", ["Vega", "Deneb"])` writes them. Raw
bytes have one more axis, with a byte each, which `value_shape` says.

## Servers

```py
store = torchzarr.open("gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr")
batch = store.read(["2m_temperature", "mean_sea_level_pressure"], [1000, 5, 70_000])
```

An address has no options. They go into what fsspec makes of it, such as `anon=True` for what everybody may read:

```py
import fsspec

store = torchzarr.open(fsspec.get_mapper("s3://mur-sst/zarr-v1", anon=True))
store["analysed_sst"][1000, 9000:10000, 18000:19000]
```

- Only the chunks that a read needs travel, up to 128 at the same time. `threads=` limits the threads that unpack, and not
  the questions.
- In shards, only the wanted chunks travel, after the table that says where they are. The tables stay in memory.
- A chunk stays in memory as it has come if less than half of it was needed.
- An answer that fails is asked for up to four times. After that, it is an error.
- `create` and `mode="r+"` work there as well, if fsspec can write and delete files. Nobody can keep others away from a file
  on a server, so only one may append, or change the same chunk, at the same time.
- `keys()`, `arrays` and `groups` need consolidated metadata, or a server that lists its files. Without both they are an
  error, and what has a known name can still be opened by it.

## Zip files

`torchzarr.open("weather.zarr.zip")` reads a store in a zip file without unpacking it, also on a server, and from bytes or an
open file. This is quickest if the zip file itself packs nothing, because the chunks are packed already:

```python
import pathlib
import zipfile

with zipfile.ZipFile("weather.zarr.zip", "w", zipfile.ZIP_STORED) as packed:
    for path in sorted(pathlib.Path("weather.zarr").rglob("*")):
        if path.is_file():
            packed.write(path, path.relative_to("weather.zarr"))
torchzarr.open("weather.zarr.zip")["t2m"].shape  # (24, 40, 50)
```

A store of zarr-python can write a zip file. If a chunk is written twice, the file has both, and the last one counts:

```python
from zarr.storage import ZipStore

with ZipStore("results.zarr.zip", mode="w") as packed:
    torchzarr.create(packed).create_array("warm", t2m[:4] > 0, chunks=(1, 40, 50))
```

## Icechunk

A store of [Icechunk](https://icechunk.io) has versions, as a repository of Git has. torchzarr reads both formats of it
without the library, and opens the newest version of the branch `main` unless you name another one:

```python
import icechunk

repository = icechunk.Repository.create(icechunk.local_filesystem_storage("results.icechunk"))
session = repository.writable_session("main")
torchzarr.create(session.store).create_array("warm", t2m[:4] > 0, chunks=(1, 40, 50))
first = session.commit("the first four times")
repository.create_tag("v1", first)

results = torchzarr.open("results.icechunk")  # or with branch="main", tag="v1", or snapshot=first
results["warm"].shape  # (4, 40, 50)
results.snapshot == first  # True
```

What is open stays the same version, whatever others commit. Only the library can make a new version, so writes go into one
of its sessions, as above. torchzarr can read from a session too, but a path or an address is quicker.

The chunks of a virtual store are parts of other files, such as NetCDF or GRIB, which can be anywhere. torchzarr reads only
those in places that you name, with the options of fsspec for each:

```py
options = {"anon": True, "client_kwargs": {"region_name": "us-west-2"}}
store = torchzarr.open(
    fsspec.get_mapper("s3://nasa-waterinsight/virtual-zarr-store/NLDAS-3-icechunk", **options),
    elsewhere={"s3://nasa-waterinsight/NLDAS3/forcing/daily/": options},
)
```

A store can have the date or the etag of such a file. If somebody has changed the file since then, reading it is an error.

## JAX and NumPy

```python
store = torchzarr.open("weather.zarr", "numpy")  # or "jax"
store["t2m"][0]
store["t2m"].read(0, library="torch")
```

`device=` works for JAX too, with a name such as `"gpu"` or `"cuda:1"`, a device of JAX, or a sharding.

JAX has no numbers with 64 bits unless `jax_enable_x64` is on. Without it, such an array is an error, and never becomes one
of 32 bits.
