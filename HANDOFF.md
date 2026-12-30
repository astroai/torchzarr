# Handoff: torchzarr

State on 29 December 2026. For whoever goes on with it, a person or an agent. The [README](README.md) says what it reads,
what it promises, and how to build and test it. [The guide](docs/guide.md) is for its users.

- **What it is.** Arrays of Zarr 2 and 3 into tensors, in Rust, without zarr-python and NumPy. It began as a part of
  torchvisibility. It does not write. It stands on [bolide](https://github.com/astroai/bolide) at `8983c4bd`.
- **State.** All 172 tests pass on Linux. Parts of ERA5, MUR SST, the National Water Model, CMIP6, GFS, ECMWF and Sentinel-2
  equal those of zarr-python. It is private, and not on PyPI.

`export CARGO_NET_GIT_FETCH_WITH_CLI=true` lets cargo fetch bolide, which is private, with the login of git.

## Open

1. torchvisibility still has a copy of the reader. Its branch `torchzarr` takes this one, and waits to be merged.
2. It does not read Icechunk, records, bfloat16, chunks of different sizes, or filters such as `delta`. It says so in an
   error.
3. io-harness has no questions about it, and the wheels for the Mac, ARM and Windows have not run anywhere.
4. A new commit of bolide has to be taken by all libraries that stand on it at the same time. bolide's own `HANDOFF.md`
   has the list.
