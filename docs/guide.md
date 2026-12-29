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

`torchzarr.open` takes a path, an address, a mapping of fsspec, a `UPath`, and the stores of zarr-python that are on a disk
or stand on fsspec.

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
- `keys()`, `arrays` and `groups` need consolidated metadata, or a server that lists its files. Without both they are an
  error, and what has a known name can still be opened by it.

## JAX and NumPy

```python
store = torchzarr.open("weather.zarr", "numpy")  # or "jax"
store["t2m"][0]
store["t2m"].read(0, library="torch")
```

JAX has no numbers with 64 bits unless `jax_enable_x64` is on. Without it, such an array is an error, and never becomes one
of 32 bits.
