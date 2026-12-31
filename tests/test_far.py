"""Stores on servers, and on everything else that fsspec knows."""

import collections
import email.utils
import http.server
import math
import pathlib
import pickle
import shutil
import threading
import time
import urllib.parse

import numpy as np
import pytest
import torch
import zarr
import zarr.codecs

import torchzarr

fsspec = pytest.importorskip("fsspec")
pytest.importorskip("aiohttp")

rng = np.random.default_rng(5)


FOREVER = "Fri, 31 Dec 9999 23:59:59 GMT"


class Server(http.server.ThreadingHTTPServer):
    """The files of a folder over HTTP."""

    daemon_threads = True
    request_queue_size = 256

    def __init__(self, folder):
        self.folder, self.delay = pathlib.Path(folder), 0
        # The path and the range of everything that somebody has asked for, and how many answers were due at most.
        self.questions, self.busy, self.most = [], 0, 0
        # What to say instead of the right answer, or None: from the path, how often it was asked for, and the bytes.
        self.change = lambda path, times, body: None
        self.times, self.lock = collections.Counter(), threading.Lock()
        self.has_dates = False
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def __truediv__(self, name):
        return f"http://127.0.0.1:{self.server_port}/{name}"

    def take(self):
        """The questions since the last time."""
        questions, self.questions = self.questions, []
        return questions


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # An answer goes out in two parts, and the second would wait until the client has confirmed the first, which macOS does
    # after up to 0.1 seconds.
    disable_nagle_algorithm = True

    def do_GET(self):
        server, name, part = self.server, urllib.parse.unquote(self.path).lstrip("/"), self.headers.get("Range")
        with server.lock:
            server.questions.append((name, part))
            server.times[name, part] += 1
            times = server.times[name, part]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay)
        status, body = self.find(server.folder / name, part)
        status, body = server.change(name, times, body) or (status, body)
        if status in (200, 206) and server.has_dates:
            about = (server.folder / name).stat()
            date, etag = int(about.st_mtime), f'"{about.st_mtime_ns:x}-{about.st_size:x}"'
            latest = email.utils.parsedate_to_datetime(self.headers.get("If-Unmodified-Since", FOREVER)).timestamp()
            if self.headers.get("If-Match", etag).strip('"') != etag.strip('"') or date > latest:
                status, body = 412, b""
        with server.lock:
            server.busy -= 1
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if status == 206:
            size = (server.folder / name).stat().st_size
            start = part.removeprefix("bytes=").split("-")[0] or size - len(body)
            self.send_header("Content-Range", f"bytes {start}-{int(start) + len(body) - 1}/{size}")
        if status in (200, 206) and server.has_dates:
            self.send_header("Last-Modified", email.utils.formatdate(date, usegmt=True))
            self.send_header("ETag", etag)
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(body)

    do_HEAD = do_GET

    def do_PUT(self):
        server, name = self.server, self.path.lstrip("/")
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with server.lock:
            server.questions.append((self.command, name))
            server.times[self.command, name] += 1
            times = server.times[self.command, name]
            server.busy += 1
            server.most = max(server.most, server.busy)
        time.sleep(server.delay)
        status, answer = server.change(name, times, body) or (200, b"")
        path = server.folder / name
        if status == 200 and self.command == "PUT":
            path.parent.mkdir(parents=True, exist_ok=True)
            # As with every store of objects, nobody can see half of a new file.
            new = path.with_name(f".{threading.get_ident()}")
            new.write_bytes(body)
            new.replace(path)
        elif status == 200:
            status = 200 if path.exists() else 404
            path.unlink(missing_ok=True)
        with server.lock:
            server.busy -= 1
        self.send_response(status)
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    do_DELETE = do_PUT

    def find(self, path, part):
        if not path.is_file():
            return 404, b""
        body = path.read_bytes()
        if part is None:
            return 200, body
        start, end = part.removeprefix("bytes=").split("-")
        body = body[-int(end) :] if not start else body[int(start) : int(end) + 1 if end else None]
        return 206, body

    def log_message(self, *text):
        pass


@pytest.fixture
def server(tmp_path):
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


def in_time(server, trips, call):
    """What `call` returns, if it takes less time than so many answers one after the other. Other tests need the processor
    as well, so one of a few tries has to be quick enough."""
    tries = []
    for _ in range(5):
        begin = time.perf_counter()
        found = call()
        tries.append(round(time.perf_counter() - begin, 2))
        if tries[-1] < trips * server.delay:
            return found
    pytest.fail(f"it took {tries} seconds, and one answer takes {server.delay}. At most {server.most} came at once")


def make(path, version=3, shards=None, count=5):
    """A store with several arrays that have the same axes."""
    options = {"shards": shards} if shards else {}
    group = zarr.open_group(path, mode="w", zarr_format=version, attributes={"a": 1})
    values = rng.normal(size=(count, 12, 40, 50)).astype("f4")
    for i in range(count):
        group.create_array(f"v{i}", data=values[i], chunks=(1, 20, 25), **options)
    group.create_array("inner/names", data=np.array(["a", "bc"]))
    zarr.consolidate_metadata(path)
    return values


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("version", "shards"), [(2, None), (3, None), (3, (4, 40, 50))])
def test_same_as_on_the_disk(server, tmp_path, version, shards):
    make(tmp_path / "a.zarr", version, shards)
    near, far = torchzarr.open(tmp_path / "a.zarr"), torchzarr.open(server / "a.zarr")
    assert far.path == server / "a.zarr" and far["v0"].path == server / "a.zarr/v0"
    assert (far.arrays, far.groups, far.attributes) == (near.arrays, near.groups, near.attributes)
    assert far["inner/names"][:] == ["a", "bc"]
    for index in [..., 3, ([5, 1, 1], slice(3, 30, 2)), (slice(None), 7, [4, 49])]:
        assert torch.equal(far["v1"][index], near["v1"][index])
    starts = np.stack([rng.integers(0, 12, 60), rng.integers(0, 30, 60), rng.integers(0, 40, 60)], 1)
    assert torch.equal(far["v2"].crops(starts, (10, 10)), near["v2"].crops(starts, (10, 10)))
    one, other = far.read(["v0", "v4"], [3, 2]), near.read(["v0", "v4"], [3, 2])
    assert all(torch.equal(one[name], other[name]) for name in other)
    copy = pickle.loads(pickle.dumps(far["v3"]))
    assert torch.equal(copy[:], near["v3"][:])
    # An array on its own.
    assert torch.equal(torchzarr.open(server / "a.zarr/v3")[:], near["v3"][:])
    with pytest.raises(FileNotFoundError):
        torchzarr.open(server / "a.zarr/v9")
    with pytest.raises(KeyError):
        far["v9"]


@pytest.mark.parametrize("shards", [None, (4, 40, 50)])
def test_few_round_trips(server, tmp_path, shards):
    values = make(tmp_path / "a.zarr", shards=shards)
    address, names = server / "a.zarr", [f"v{i}" for i in range(5)]
    fsspec.filesystem("http")
    server.delay = 0.3
    # The descriptions come together. Then those of all arrays are known.
    in_time(server, 2, lambda: torchzarr.open(address)["v1"])
    # The tables of all shards first, if there are any, and then the chunks of all arrays.
    trips = 3 if shards else 2
    stores = [torchzarr.open(address) for _ in range(5)]
    found = in_time(server, trips, lambda: stores.pop().read(names, [7, 2]))
    np.testing.assert_array_equal(np.stack([found[name] for name in names]), values[:, [7, 2]])
    starts = np.stack([np.arange(12), rng.integers(0, 30, 12), rng.integers(0, 40, 12)], 1)
    stores = [torchzarr.open(address) for _ in range(5)]
    found = in_time(server, trips, lambda: stores.pop()["v2"].crops(starts, (10, 10)))
    np.testing.assert_array_equal(found, [values[2, t, y : y + 10, x : x + 10] for t, y, x in starts])


def test_no_chunk_twice(server, tmp_path):
    values = make(tmp_path / "a.zarr")
    array = torchzarr.open(server / "a.zarr")["v0"]
    server.take()
    # Large crops, so that two of them have most of a chunk.
    starts = [[t, y, x] for t in range(12) for y in (0, 3) for x in (0, 2)]
    found = array.crops(starts, (18, 20))
    np.testing.assert_array_equal(found, [values[0, t, y : y + 18, x : x + 20] for t, y, x in starts])
    assert max(collections.Counter(server.take()).values()) == 1


def test_no_table_twice(server, tmp_path):
    """Whoever asks for the array by its name each time still has what is known about it."""
    make(tmp_path / "a.zarr", shards=(4, 40, 50))
    store = torchzarr.open(server / "a.zarr")
    for i in range(4):
        store.read(["v0", "v1"], i), store["v2"][i]
    tables = [question for question in server.take() if question[1] and question[1].startswith("bytes=-")]
    assert len(tables) == 3


@pytest.mark.parametrize("kept", [0, 1 << 28])
def test_one_read_asks_for_nothing_twice(server, tmp_path, kept):
    """Also if nothing stays in memory, and if nobody has written a shard."""
    values = make(tmp_path / "a.zarr", shards=(4, 40, 50))
    group = zarr.open_group(tmp_path / "a.zarr")
    for name in ("v0", "v1"):
        group[name][4:8] = 0
    values[:2, 4:8] = 0
    starts = np.stack([rng.integers(0, n, 40) for n in (12, 31, 31)], 1)
    store = torchzarr.open(server / "a.zarr")
    arrays = [store[name] for name in ("v0", "v1")]
    server.take()
    torchzarr.keep_unpacked(kept)
    try:
        calls = [
            lambda: arrays[0].crops(starts, (10, 20)),
            lambda: store.read(["v0", "v1"], [1, 5, 9])["v1"],
            lambda: arrays[0][...],
        ]
        found = []
        for call in calls:
            found.append(call())
            assert max(collections.Counter(server.take()).values(), default=1) == 1
    finally:
        torchzarr.keep_unpacked(1 << 28)
    crops = np.stack([values[0, t, y : y + 10, x : x + 20] for t, y, x in starts])
    for ours, wanted in zip(found, [crops, values[1, [1, 5, 9]], values[0]], strict=True):
        np.testing.assert_array_equal(ours, wanted)


@pytest.mark.parametrize("at", ["start", "end"])
def test_neighbours_in_a_shard_come_together(server, tmp_path, at):
    values = np.random.default_rng(1).normal(size=(64, 50)).astype("f4")
    group = zarr.open_group(tmp_path / "a.zarr", mode="w")
    codec = zarr.codecs.ShardingCodec(chunk_shape=(2, 50), index_location=at)
    group.create_array("values", shape=(96, 50), chunks=(32, 50), dtype="f4", serializer=codec, compressors=None)
    # Nobody has written the last shard, and one chunk of the first.
    group["values"][:64] = values
    values[4:6] = 0
    group["values"][4:6] = 0
    array = torchzarr.open(server / "a.zarr")["values"]
    server.take()
    np.testing.assert_array_equal(array[:], np.concatenate([values, np.zeros((32, 50))]))
    # Three tables, and the chunks of two shards.
    assert len(server.take()) == 5
    np.testing.assert_array_equal(array[62:64], values[62:64])
    assert len(server.take()) == 1


def test_a_large_array_comes_bit_by_bit(server, tmp_path):
    values = np.arange(1000 * 16, dtype="i4").reshape(1000, 16)
    zarr.open_group(tmp_path / "a.zarr", mode="w").create_array("values", data=values, chunks=(1, 16))
    array = torchzarr.open(server / "a.zarr")["values"]
    server.take()
    server.most, server.delay = 0, 0.005
    np.testing.assert_array_equal(array[:], values)
    assert len(server.take()) == 1000 and 16 < server.most <= 128
    server.most = 0
    np.testing.assert_array_equal(array.crops(np.arange(1000), (1,))[:, 0], values)
    assert 16 < server.most <= 128


def test_files_that_only_fsspec_knows(tmp_path):
    values = make(tmp_path / "a.zarr")
    memory, name = fsspec.filesystem("memory"), f"/{tmp_path.name}"
    memory.put(str(tmp_path / "a.zarr"), f"{name}/a.zarr", recursive=True)
    shutil.make_archive(tmp_path / "a", "zip", tmp_path / "a.zarr")
    mapper = memory.get_mapper(f"{name}/a.zarr")
    stores = [mapper, zarr.storage.LocalStore(tmp_path / "a.zarr"), zarr.storage.FsspecStore.from_mapper(mapper)]
    for source in [f"memory:/{name}/a.zarr", f"zip://::{tmp_path / 'a.zip'}", *stores]:
        store = torchzarr.open(source)
        np.testing.assert_array_equal(store["v1"][2:4], values[1, 2:4])
    assert store.keys() == ["inner", "v0", "v1", "v2", "v3", "v4"]
    memory.rm(name, recursive=True)


@pytest.mark.parametrize("version", [2, 3])
def test_a_store_without_a_summary(server, tmp_path, version):
    values = np.arange(60, dtype="i4").reshape(6, 10)
    root = zarr.open_group(tmp_path / "a.zarr", mode="w", zarr_format=version, attributes={"a": 1})
    root.create_group("inner").create_array("values", data=values, chunks=(4, 4))
    memory, name = fsspec.filesystem("memory"), f"/{tmp_path.name}"
    memory.put(str(tmp_path / "a.zarr"), name, recursive=True)
    group = torchzarr.open(f"memory:/{name}")
    assert group.attributes == {"a": 1} and group.groups == ["inner"] and group.arrays == []
    assert group["inner"].arrays == ["values"] and "inner/values" in group and "other" not in group
    np.testing.assert_array_equal(group["inner/values"][:], values)
    memory.rm(name, recursive=True)
    # This server does not list its files, but whoever has a name gets what it has.
    group = torchzarr.open(server / "a.zarr")
    np.testing.assert_array_equal(group["inner/values"][:], values)
    assert repr(group) == f'<torchzarr.Group "{server / "a.zarr"}">'
    with pytest.raises(OSError):
        group.keys()


def test_answers_that_fail(server, tmp_path):
    values = make(tmp_path / "a.zarr")
    server.change = lambda path, times, body: (503, b"") if "/c/" in path and times < 3 else None
    np.testing.assert_array_equal(torchzarr.open(server / "a.zarr")["v0"][:], values[0])
    server.change = lambda path, times, body: (500, b"") if path.endswith("v1/c/3/1/1") else None
    array = torchzarr.open(server / "a.zarr")["v1"]
    with pytest.raises(OSError, match="v1/c/3/1/1"):
        array.read()
    np.testing.assert_array_equal(array[5], values[1, 5])
    # Bytes that are cut off are no zeros.
    server.change = lambda path, times, body: (200, body[:-9]) if "/c/" in path else None
    with pytest.raises(OSError):
        torchzarr.open(server / "a.zarr")["v2"].crops([[0, 0, 0]], (30, 30))


class System(fsspec.get_filesystem_class("http")):
    """The one of fsspec can write files over HTTP, but does not delete any."""

    async def _rm_file(self, path, **options):
        session = await self.set_session()
        async with session.delete(path) as answer:
            self._raise_not_found_for_status(answer, path)


@pytest.fixture
def writable(server):
    """The same server, for paths and not for addresses."""
    system = System(skip_instance_cache=True)
    yield lambda name: fsspec.FSMap(server / name, system)


def is_same(server, name, array, expected):
    """What a server has for an array, as zarr-python reads it from its folder, and as this library does here and there."""
    np.testing.assert_array_equal(array[...], expected)
    np.testing.assert_array_equal(zarr.open(server.folder / name, mode="r")[...], expected)
    np.testing.assert_array_equal(torchzarr.open(server / name)[...], expected)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("version", "shards"), [(2, None), (3, None), (3, (8, 6))])
def test_writes(server, writable, version, shards):
    values = rng.normal(size=(30, 20)).astype("f4")
    options = {"chunks": (4, 3), "shards": shards, "version": version, "attributes": {"a": 1}}
    array = torchzarr.create_array(writable("x"), values, **options)
    is_same(server, "x", array, values)
    old = torchzarr.open(writable("x"), mode="r+")
    # Those who read the same rows again and again have them in memory.
    assert all(old[5:7].shape == (2, 20) for _ in range(4))
    for key in [(slice(5, 7), 3), (slice(None), slice(2, 19)), (slice(None, None, 3), 1), (6, 6), slice(None)]:
        values[key] = rng.normal(size=values[key].shape)
        old[key] = values[key]
        is_same(server, "x", old, values)
    more = rng.normal(size=(5, 20)).astype("f4")
    old.append(more)
    values = np.concatenate([values, more])
    is_same(server, "x", old, values)
    old.resize((9, 25))
    old.update_attributes({"b": [None, 2.5]})
    assert torchzarr.open(server / "x").attributes == {"a": 1, "b": [None, 2.5]}
    is_same(server, "x", old, np.pad(values[:9], ((0, 0), (0, 5))))
    old.resize((40, 25))
    is_same(server, "x", old, np.pad(values[:9], ((0, 31), (0, 5))))
    old[:] = 0
    files = [file for file in (server.folder / "x").rglob("*") if file.is_file()]
    assert {file.name for file in files} == ({"zarr.json"} if version == 3 else {".zarray", ".zattrs"})


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("version", [2, 3])
def test_groups_that_are_made_there(version):
    system = fsspec.filesystem("memory")
    place = f"memory://made/{version}"
    group = torchzarr.create(place, version=version, attributes={"title": "t"})
    group.create_array("x", np.arange(10.0), chunks=3)
    group.create_array("deep/down/y", ["a", "b"], attributes={"n": 1})
    assert group.keys() == ["deep", "x"]
    with pytest.raises(ValueError, match="there is a group or an array of Zarr already"):
        torchzarr.create(place, version=version)
    with pytest.raises(ValueError, match="there is a group or an array of Zarr already"):
        group.create_array("x", [1])
    group.consolidate()
    summary = zarr.open_consolidated(place).metadata.consolidated_metadata
    assert set(summary.metadata) >= {"deep", "x"}
    # Now the server has all descriptions in one place.
    again = torchzarr.open(place, mode="r+")
    again.create_array("z", torch.arange(4))
    assert again.keys() == ["deep", "x", "z"]
    assert again["z"][:].tolist() == [0, 1, 2, 3]
    x = again["x"]
    x[2:4] = 7
    x.append([1.0, 2.0])
    assert again["x"].shape == (12,)
    assert again["x"][:].tolist() == [0, 1, 7, 7, 4, 5, 6, 7, 8, 9, 1, 2]
    again["x"].attributes = {"units": "K"}
    assert again["x"].attributes["units"] == "K"
    again.attributes = {"title": "new"}
    np.testing.assert_array_equal(zarr.open(place, use_consolidated=False)["x"][:], again["x"][:])
    del again["deep"]
    assert again.keys() == ["x", "z"]
    assert not system.find(f"/made/{version}/deep")
    again.create_array("z", [1.5], overwrite=True)
    again.consolidate()
    assert torchzarr.open(place)["z"][:].tolist() == [1.5]
    group = torchzarr.create(place, overwrite=True)
    assert group.keys() == []
    assert len(system.find(f"/made/{version}")) == 1


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_many_files_at_the_same_time(server, shards):
    server.delay = 0.3
    values = torch.randn(64, 8)
    options = {"chunks": (2, 8), "shards": shards, "codecs": []}
    # Three questions for what is there, one for the description, and one for the chunks.
    array = in_time(server, 12, lambda: torchzarr.create_array(server / "x", values, overwrite=True, **options))
    array[:, 3] = 5
    server.take()
    in_time(server, 4, lambda: array.__setitem__((slice(None), 3), 6))
    asked = server.take()
    count = 8 if shards else 32
    assert len(asked) % (2 * count) == 0
    values[:, 3] = 6
    np.testing.assert_array_equal(zarr.open(server.folder / "x")[:], values)


def test_a_server_that_fails(server):
    array = torchzarr.create_array(server / "x", torch.arange(12.0), chunks=4)
    # A busy server gets the file again.
    server.change = lambda name, times, body: (503, b"") if name == "x/c/1" and times < 6 and times % 2 == 0 else None
    array[2:6] = -1
    assert array[:6].tolist() == [0, 1, -1, -1, -1, -1]
    server.change = lambda name, times, body: (403, b"") if name == "x/c/2" else None
    with pytest.raises((OSError, PermissionError), match="x/c/2|403|Forbidden"):
        array[7:] = 5
    server.change = lambda name, times, body: None
    assert array[8:].tolist() in ([8, 9, 10, 11], [5] * 4)
    assert array[7] == 5


def test_nobody_reads_an_old_chunk(writable):
    """Threads read all the time while another one writes. Whoever begins after a write finds what that wrote."""
    array = torchzarr.create_array(writable("x"), torch.zeros(1000, dtype=torch.int64), chunks=1000)
    done, failed = 0, []

    def read():
        while done < 30:
            before = done
            try:
                value = array[5:8].tolist()
            except OSError as error:
                value = [-1, str(error)]
            if value[0] < before or len(set(value)) > 1:
                failed.append((before, value))

    threads = [threading.Thread(target=read) for _ in range(3)]
    [thread.start() for thread in threads]
    for i in range(1, 31):
        array[:] = i
        done = i
    [thread.join() for thread in threads]
    assert not failed


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("is_known", [False, True])
def test_attributes_that_are_no_json(tmp_path, server, version, is_known):
    """Python writes more than JSON, and nobody has to know it to read the numbers."""
    half = {"a": "\udce2\udc80\udc99 é", "\udc80": ["\ud83d", "😀", "\ufdd1", "\\ud83d"], "b": "NaN"}
    attributes = {**half, "number": math.nan, "deep": {"all": [math.inf, -math.inf, 1.5]}}
    group = zarr.open_group(tmp_path / "a", mode="w", zarr_format=version, attributes=attributes)
    array = group.create_array("x", shape=(4,), chunks=(2,), dtype="<f4", attributes=attributes)
    array[:] = range(4)
    if is_known:
        zarr.consolidate_metadata(tmp_path / "a")
    for source in [tmp_path / "a", server / "a"]:
        group = torchzarr.open(source)
        assert repr(group.attributes) == repr(attributes) == repr(dict(zarr.open_group(tmp_path / "a").attrs))
        assert repr(group["x"].attributes) == repr(attributes)
        assert group["x"][:].tolist() == list(range(4))
    # Whoever changes something else leaves them as they are.
    group = torchzarr.open(tmp_path / "a", mode="r+")
    group.update_attributes({"new": 1})
    group["x"].update_attributes({"new": 1})
    group["x"].append(np.arange(4, 7, dtype="<f4"))
    theirs = zarr.open_group(tmp_path / "a", use_consolidated=False)
    for node in [theirs, theirs["x"]]:
        assert repr(dict(node.attrs)) == repr({**attributes, "new": 1})
    assert theirs["x"][:].tolist() == list(range(7))
