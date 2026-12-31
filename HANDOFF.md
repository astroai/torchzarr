# Handoff: torchzarr

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads and
writes, what it promises, and how to build and test it. [The guide](docs/guide.md) is for its users.

- **What it is.** Arrays of Zarr 2 and 3 into tensors and back, in Rust, without zarr-python and NumPy. It began as a part
  of torchvisibility. It stands on [bolide](https://github.com/astroai/bolide) at `952abc6`, which is in its `main`.
- **State.** It reads and writes all types, codecs, filters and layouts of zarr-python 3.5, apart from what is below. All
  tests pass on Linux, macOS and Windows. All answers about the public stores of
  [io-harness](https://github.com/astroai/io-harness) equal those of zarr-python: 252 about the first ones, and 1,843 about
  more than 50 others, four of them of Icechunk. Those have found five faults that random files had not. It is not on PyPI.

## How it is made

- A chunk goes through a list of steps (`codecs.rs`). Chunks of one Blosc or without a codec have a quicker way, which finds
  the blocks that a read needs.
- A write shares the values out among files (`write.rs`), puts each file together in memory, and replaces it. On a disk,
  `bolide_base::changing` keeps others away from the old file for as long as that takes.
- What a process knows of a server counts only until its next write there (`far.rs`).
- Chunks of different sizes (`uneven.rs`) are several arrays with chunks of one size, so that nothing else has to know of
  them.
- A zip file (`zip.rs`) is a store far away like those on servers. So is a store of Icechunk (`ice.rs`, `flat.rs`), which
  gives the names of Zarr to parts of its own files, and of files elsewhere (`elsewhere.rs`, `python/originals.py`). Each
  read of those asks for their dates, and nothing keeps these.
- Any other store of zarr-python is made into a file system of fsspec (`python/stores.py`). That is how a session of Icechunk
  and an open zip file are written.
- Python writes `NaN` and halves of letters into JSON, where they are not allowed. `loose.rs` makes texts of them that no file
  has, and turns them back at the end.
- Many short rows, as in arrays with one axis or with a step along the last one, are copied by `Runs` in `part.rs`. One loop
  for each size of a value makes that quick.

## Open

1. Not covered, with an error that says so: floats of 8 bits and fewer (bolide has no such types, and neither has
   zarr-python), writes of zfp, chunks of Icechunk that are messages of GRIB (`gribberish`), and commits to Icechunk, which
   its library makes. Zstandard's own checksum is checked in a read, and not written.
2. Chunks of Icechunk in files elsewhere have only been compared with its library in one public store, NLDAS-3
   (`s3://nasa-waterinsight`), and by hand.
3. No GPU has been tried. For the Mac, ARM and Windows, only GitHub's checks have run it.
4. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
