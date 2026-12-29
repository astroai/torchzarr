"""How long torchzarr and zarr-python take for the same: `python bench/run.py STORE [ARRAY]...`

It reads arrays with at least two axes, from the memory of the system. The times are milliseconds, the best of some.
"""

import sys
import time

import numpy as np
import torch
import zarr

import torchzarr

rng = np.random.default_rng(1)


def best(work, tries=5):
    times = []
    for _ in range(tries + 1):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return f"{1000 * min(times[1:]):8.2f}"


def main(store, *names):
    ours, theirs = torchzarr.open(store), zarr.open_group(store, mode="r")
    print(f"{'':42}zarr-python  torchzarr")

    def row(what, old, new):
        print(f"{what:42}{best(old):>11}{best(new):>11}")

    first = ours.arrays[0]
    row("open an array", lambda: zarr.open_group(store, mode="r")[first], lambda: torchzarr.open(store)[first])
    for name in names or ours.arrays:
        old, new = theirs[name], ours[name]
        if new.ndim < 2 or min(new.shape[-2:]) < 256:
            continue
        assert torch.equal(new[...].nan_to_num(), torch.from_numpy(old[...]).nan_to_num())
        row(f"{name}: all", lambda: old[...], lambda: new[...])
        if new.ndim > 2:
            count = new.shape[0]
            row(f"{name}: one place on the first axis", lambda: old[count // 2], lambda: new[count // 2])
            some = lambda: rng.permutation(count)[:16]
            row(f"{name}: 16 random ones", lambda: old.oindex[some()], lambda: new[some()])
        for size, count in ((256, 1), (128, 64)):
            ends = [length - 1 for length in new.shape[:-2]] + [length - size for length in new.shape[-2:]]
            starts = lambda: np.stack([rng.integers(0, end + 1, count) for end in ends], 1)

            def crops():
                boxes = []
                for *front, y, x in starts().tolist():
                    boxes.append(old[(*front, slice(y, y + size), slice(x, x + size))])
                return np.stack(boxes)

            row(f"{name}: {count} crops of {size} x {size}", crops, lambda: new.crops(starts(), (size, size)))


if __name__ == "__main__":
    main(*sys.argv[1:])
