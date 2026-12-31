# Handoff: torchzarr

State on 31 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads and
writes, what it promises, and how to build and test it. [The guide](docs/guide.md) is for its users.

- **What it is.** Arrays of Zarr 2 and 3 into tensors and back, in Rust, without zarr-python and NumPy. It began as a part
  of torchvisibility. It stands on [bolide](https://github.com/astroai/bolide) at `0f38c1b`, the end of the branch of
  [bolide's pull request 1](https://github.com/astroai/bolide/pull/1). That has to be merged with a merge commit, or cargo
  does not find this commit any more.
- **State.** It reads and writes all types, codecs, filters and layouts of zarr-python 3.5, apart from what is below. All
  tests pass on Linux. All 252 answers about the public stores of
  [io-harness](https://github.com/astroai/io-harness) equal those of zarr-python. It is not on PyPI.

## How it is made

- A chunk goes through a list of steps (`codecs.rs`). Chunks of one Blosc or without a codec have a quicker way, which finds
  the blocks that a read needs.
- A write shares the values out among files (`write.rs`), puts each file together in memory, and replaces it. On a disk,
  `bolide_base::changing` keeps others away from the old file for as long as that takes.
- What a process knows of a server counts only until its next write there (`far.rs`).
- Chunks of different sizes (`uneven.rs`) are several arrays with chunks of one size, so that nothing else has to know of
  them.
- A zip file (`zip.rs`) is a store far away like those on servers.

## Open

1. torchvisibility still has a copy of the reader. Its branch takes this one.
2. Not covered: Icechunk, floats of 8 bits and fewer, and writes of zfp, of whole numbers with 2 or 4 bits and into zip
   files. All of them are errors that say so. Zstandard's own checksum is checked in a read, and not written.
3. The wheels for the Mac, ARM and Windows have not run anywhere, and no GPU has been tried.
4. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
