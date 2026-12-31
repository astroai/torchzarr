"""Files that another program changes, and those that are damaged."""

import contextlib
import itertools
import json
import shutil
import threading
import time

import numpy as np
import pytest
import torch
import zarr

import torchzarr

rng = np.random.default_rng(11)


@pytest.mark.parametrize("shards", [None, (8, 64)])
@pytest.mark.parametrize("codec", [None, "zstd", "blosc"])
def test_a_chunk_that_another_program_writes(tmp_path, codec, shards):
    """No answer mixes two versions of a chunk."""
    codecs = {"zstd": zarr.codecs.ZstdCodec(level=1), "blosc": zarr.codecs.BloscCodec(cname="lz4"), None: None}
    options = {"compressors": codecs[codec], "shards": shards}
    array = zarr.create_array(tmp_path / "a", shape=(8, 64), dtype="i4", chunks=(8, 64), **options)
    array[:] = 1
    ours, stop = torchzarr.open(tmp_path / "a"), threading.Event()

    def write():
        i = 2
        while not stop.is_set():
            # On Windows, zarr-python cannot replace a file that somebody reads just then, and gives up after 0.3 s.
            with contextlib.suppress(PermissionError):
                array[:] = i
            i += 1

    writer = threading.Thread(target=write)
    writer.start()
    try:
        # Other tests need the processor as well.
        seen, end = set(), time.monotonic() + 30
        for i in itertools.count():
            if i >= 150 and len(seen) > 5 or time.monotonic() > end:
                break
            found = ours[2:7, ::3]
            assert (found == found[0, 0]).all()
            seen.add(int(found[0, 0]))
        assert len(seen) > 5 and 0 not in seen
    finally:
        stop.set()
        writer.join()


def damage(bytes_):
    data = bytearray(bytes_)
    for _ in range(rng.integers(1, 4)):
        at = int(rng.integers(0, max(len(data), 1)))
        match rng.integers(4):
            case 0 if data:
                data[at % len(data)] ^= 1 << rng.integers(8)
            case 1:
                del data[at:]
            case 2:
                data[at : at + 4] = rng.choice([0, 1, 0x7F, 0xFF]).item().to_bytes(1, "little") * 4
            case _:
                data[at:at] = data[:7]
    return bytes(data)


def test_damaged_files(tmp_path):
    """Any answer is fine but a crash or an exception that is about our own faults."""
    values = np.arange(24 * 30, dtype="f4").reshape(24, 30)
    options = {
        "zstd": {"compressors": zarr.codecs.ZstdCodec()},
        "blosc": {"compressors": zarr.codecs.BloscCodec()},
        "shards": {"shards": (12, 30), "compressors": zarr.codecs.GzipCodec()},
        "plain": {"compressors": None},
    }
    for name, some in options.items():
        zarr.create_array(tmp_path / "a" / name, data=values, chunks=(6, 10), **some)
        zarr.create_array(tmp_path / "2" / name, data=values, chunks=(6, 10), zarr_format=2)
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    failed = 0
    for i in range(1500):
        path = files[i % len(files)]
        good = path.read_bytes()
        path.write_bytes(damage(good))
        array = next(parent for parent in path.parents if parent.parent.parent == tmp_path)
        try:
            ours = torchzarr.open(array)
            if ours.ndim == 2 and ours.dtype != "str" and np.prod(ours.shape) < 1e6:
                ours[:]
                ours.crops([[0, 0], [3, 4]], (5, 6))
        except (OSError, NotImplementedError, IndexError, ValueError, TypeError):
            failed += 1
        path.write_bytes(good)
    assert failed > 300


def test_what_is_missing(tmp_path):
    values = np.ones((4, 4), "f4")
    zarr.create_array(tmp_path / "a", data=values, chunks=(2, 2), fill_value=7)
    ours = torchzarr.open(tmp_path / "a")
    shutil.rmtree(tmp_path / "a/c/0")
    assert torch.equal(ours[:], torch.tensor([[7.0] * 4] * 2 + [[1.0] * 4] * 2))
    about = json.loads((tmp_path / "a/zarr.json").read_text())
    for name in ("shape", "chunk_grid", "codecs", "data_type"):
        (tmp_path / "a/zarr.json").write_text(json.dumps({key: value for key, value in about.items() if key != name}))
        with pytest.raises((OSError, NotImplementedError)):
            torchzarr.open(tmp_path / "a")


@pytest.mark.parametrize("version", [2, 3])
def test_an_array_that_grows(tmp_path, version):
    """What stays open is not used once somebody has written another description."""
    group = zarr.open_group(tmp_path / "a", mode="w", zarr_format=version)
    array = group.create_array("x", data=np.zeros((2, 3), "i4"), chunks=(2, 3))
    ours = torchzarr.open(tmp_path / "a")
    for wait in (0, 0, 0, 0, 3.1, 3.1, 0):
        time.sleep(wait)
        assert ours["x"].shape == array.shape and ours.read(["x"])["x"].shape == array.shape
        array.append(np.ones((2, 3), "i4"))
        array.attrs["rows"] = array.shape[0]
        assert ours["x"].shape == array.shape and ours.read(["x"])["x"].shape == array.shape
        assert ours["x"].attributes == {"rows": array.shape[0]}
        assert (ours["x"][2:] == 1).all()
