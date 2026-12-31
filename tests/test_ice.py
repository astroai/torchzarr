"""Stores of Icechunk."""

import datetime
import os
import pathlib
import pickle
import shutil

import numpy as np
import pytest
import torch
import zarr

import torchzarr
from test_far import Server, in_time

icechunk = pytest.importorskip("icechunk")
fsspec = pytest.importorskip("fsspec")
icechunk.set_logs_filter("error")

pytestmark = pytest.mark.filterwarnings("ignore")
rng = np.random.default_rng(8)

VERSIONS = [1, 2]


@pytest.fixture
def server(tmp_path):
    server = Server(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


def create(path, version=2, containers=None, inline=None, **manifest):
    """A new store. The addresses in `containers` begin with their keys, and the values are their names, or None."""
    local = icechunk.local_filesystem_store
    http = icechunk.http_store()
    places = {
        prefix: icechunk.VirtualChunkContainer(prefix, local(prefix[7:]) if prefix.startswith("file") else http, name)
        for prefix, name in (containers or {}).items()
    }
    config = icechunk.RepositoryConfig(
        inline_chunk_threshold_bytes=inline,
        virtual_chunk_containers=places,
        manifest=icechunk.ManifestConfig(**manifest) if manifest else None,
    )
    storage = icechunk.local_filesystem_storage(str(path))
    allowed = dict.fromkeys(places)
    return icechunk.Repository.create(
        storage, config=config, spec_version=version, authorize_virtual_chunk_access=allowed
    )


def make(path, version=2, **options):
    """A store with two commits, a tag at the first and a branch that goes another way. All of them with their values."""
    repo = create(path, version, **options)
    values = {
        "x": rng.normal(size=(40, 30)).astype("f4"),
        "deep/down/y": np.arange(7),
        "s": rng.integers(0, 9, (64, 64)),
        "one": np.array(5.5),
        "c": np.arange(6).reshape(2, 3),
    }
    session = repo.writable_session("main")
    group = zarr.create_group(session.store, attributes={"title": "t"})
    group.create_array("x", data=values["x"], chunks=(4, 5), dimension_names=["a", "b"])
    group.create_array("deep/down/y", data=values["deep/down/y"], chunks=3, attributes={"units": "m"})
    group.create_array("s", data=values["s"], chunks=(8, 8), shards=(32, 32))
    group.create_array("one", data=values["one"])
    group.create_array("c", data=values["c"], chunks=(1, 2))
    group.create_array("empty", shape=(9, 9), dtype="i2", chunks=4, fill_value=3)
    first = session.commit("first")
    repo.create_tag("v1.0", first)

    session = repo.writable_session("main")
    group = zarr.open_group(session.store)
    newer = values | {"x": values["x"].copy()}
    newer["x"][3:9, 7:20] = 1
    group["x"][3:9, 7:20] = 1
    del group["c"], newer["c"]
    second = session.commit("second")

    repo.create_branch("dev", first)
    session = repo.writable_session("dev")
    zarr.open_group(session.store)["x"][:] = 0
    third = session.commit("third")
    other = values | {"x": np.zeros_like(values["x"])}
    return repo, {first: values, second: newer, third: other}


def check(group, values):
    assert group.attributes == {"title": "t"}
    assert group.keys() == sorted({name.split("/")[0] for name in values} | {"empty"})
    assert group["deep/down/y"].attributes == {"units": "m"}
    for name, expected in values.items():
        found = group[name][...] if expected.ndim else group[name][()]
        np.testing.assert_array_equal(found, expected)
    assert torch.equal(group["empty"][:], torch.full((9, 9), 3, dtype=torch.int16))
    np.testing.assert_array_equal(group["x"][3:9, [1, 28]], values["x"][3:9, [1, 28]])
    np.testing.assert_array_equal(group["s"][30:40, 5], values["s"][30:40, 5])
    crops = group["x"].crops([[0, 1], [30, 20]], (10, 10))
    np.testing.assert_array_equal(crops[1], values["x"][30:40, 20:30])


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("inline", [0, 100, 60000])
def test_same_as_icechunk(tmp_path, server, version, inline):
    repo, all_values = make(tmp_path / "a", version, inline=inline)
    first, second, third = all_values
    repo.create_tag("gone", second)
    repo.delete_tag("gone")
    for source in [tmp_path / "a", str(tmp_path / "a"), server / "a", fsspec.get_mapper(server / "a")]:
        group = torchzarr.open(source)
        assert group.snapshot == second and group["x"].snapshot == second
        check(group, all_values[second])
        assert "c" not in group and "x/c" not in group
        for choice, snapshot in [
            ({"branch": "main"}, second),
            ({"branch": "dev"}, third),
            ({"tag": "v1.0"}, first),
            ({"snapshot": third}, third),
        ]:
            found = torchzarr.open(source, **choice)
            assert found.snapshot == snapshot
            check(found, all_values[snapshot])
        for choice in [{"branch": "v1.0"}, {"tag": "main"}, {"tag": "gone"}, {"snapshot": "1CECHNKREP0F1RSTCMTG"}]:
            with pytest.raises((ValueError, FileNotFoundError), match="does not have|there is no store of Icechunk"):
                torchzarr.open(source, **choice)
    with pytest.raises(ValueError, match="one of branch, tag and snapshot"):
        torchzarr.open(tmp_path / "a", branch="main", tag="v1.0")
    for wrong in ["", "../../x", first.lower(), first[:-1], first + "0"]:
        with pytest.raises(ValueError, match="not the name of a snapshot"):
            torchzarr.open(tmp_path / "a", snapshot=wrong)


@pytest.mark.parametrize("version", VERSIONS)
def test_new_commits(tmp_path, version):
    """What is open stays as it is, also in another process."""
    repo, all_values = make(tmp_path / "a", version)
    group = torchzarr.open(tmp_path / "a", "numpy")
    session = repo.writable_session("main")
    zarr.open_group(session.store)["x"][:] = 7
    newest = session.commit("more")
    assert torchzarr.open(tmp_path / "a").snapshot == newest
    for again in [group, pickle.loads(pickle.dumps(group))]:
        assert again.snapshot == list(all_values)[1]
        np.testing.assert_array_equal(again["x"][:], all_values[again.snapshot]["x"])
    again = pickle.loads(pickle.dumps(group["deep"]["down/y"]))
    assert again.snapshot == group.snapshot and again[:].tolist() == list(range(7))


def test_an_array_at_the_root(tmp_path):
    repo = create(tmp_path / "a")
    session = repo.writable_session("main")
    zarr.create_array(session.store, data=np.arange(10), chunks=3)
    session.commit("x")
    array = torchzarr.open(tmp_path / "a")
    assert isinstance(array, torchzarr.Dataset) and array.snapshot
    assert array[:].tolist() == list(range(10))


def test_nothing_in_it(tmp_path):
    create(tmp_path / "a")
    for choice in [{}, {"branch": "main"}, {"snapshot": "1CECHNKREP0F1RSTCMT0"}]:
        with pytest.raises(FileNotFoundError, match="there is no group or array of Zarr"):
            torchzarr.open(tmp_path / "a", **choice)


@pytest.mark.parametrize("name", ["folder", "file", "zarr"])
def test_other_stores_have_no_versions(tmp_path, server, name):
    (tmp_path / "folder/refs").mkdir(parents=True)
    (tmp_path / "file").mkdir()
    (tmp_path / "file/repo").write_bytes(b"ICE")
    torchzarr.create(tmp_path / "zarr")
    for source in [tmp_path / name, server / name]:
        with pytest.raises(FileNotFoundError, match="there is no store of Icechunk with a tag"):
            torchzarr.open(source, tag="x")
        if name != "zarr":
            with pytest.raises(FileNotFoundError, match="there is no group or array of Zarr"):
                torchzarr.open(source)
        else:
            assert torchzarr.open(source).snapshot is None
    with pytest.raises(ValueError, match="bytes have no versions"):
        torchzarr.open(b"PK", tag="x")


def test_nobody_writes_there(tmp_path):
    make(tmp_path / "a")
    files = {file: file.read_bytes() for file in (tmp_path / "a").rglob("*") if file.is_file()}
    group = torchzarr.open(tmp_path / "a", mode="r+")
    for change in [
        lambda: group["x"].__setitem__(0, 1),
        lambda: group["x"].append(np.ones((1, 30), "f4")),
        lambda: group["x"].resize((50, 30)),
        lambda: group.update_attributes({"a": 1}),
        lambda: group.create_array("z", [1]),
        lambda: group.create_group("z"),
        lambda: group.__delitem__("x"),
        lambda: torchzarr.create(tmp_path / "a", overwrite=True),
        lambda: torchzarr.create_array(tmp_path / "a", [1]),
    ]:
        with pytest.raises(NotImplementedError, match="nobody can change a store of Icechunk"):
            change()
    assert files == {file: file.read_bytes() for file in (tmp_path / "a").rglob("*") if file.is_file()}


def splits(**sizes):
    axes = {icechunk.ManifestSplitDimCondition.DimensionName(name): size for name, size in sizes.items()}
    any_array = icechunk.ManifestSplitCondition.AnyArray()
    return icechunk.ManifestSplittingConfig.from_dict({any_array: axes})


@pytest.mark.parametrize("version", VERSIONS)
def test_many_manifests(tmp_path, server, version):
    repo = create(tmp_path / "a", version, splitting=splits(a=7, b=11))
    values = rng.integers(0, 100, (60, 50))
    session = repo.writable_session("main")
    group = zarr.create_group(session.store)
    group.create_array("x", data=values, chunks=(2, 2), dimension_names=["a", "b"])
    # Only some of its manifests exist.
    part = group.create_array("part", shape=(60, 50), dtype="i4", chunks=(2, 2), dimension_names=["a", "b"])
    part[40:44, 30:32] = 1
    session.commit("x")
    count = len(list((tmp_path / "a/manifests").iterdir()))
    assert count >= 16
    expected = np.zeros((60, 50), "i4")
    expected[40:44, 30:32] = 1
    for source in [tmp_path / "a", server / "a"]:
        group = torchzarr.open(source)
        np.testing.assert_array_equal(group["x"][:], values)
        np.testing.assert_array_equal(group["part"][:], expected)
        np.testing.assert_array_equal(torchzarr.open(source)["x"][[59, 0, 20]], values[[59, 0, 20]])


def test_few_round_trips(tmp_path, server):
    _, values = make(tmp_path / "a", inline=0)
    server.delay = 0.1
    expected = list(values.values())[1]
    # The versions, the snapshot, the descriptions, the manifest and the chunks.
    group = in_time(server, 6, lambda: torchzarr.open(server / "a", branch="main"))
    server.take()
    assert np.array_equal(in_time(server, 4, lambda: group["x"][:]), expected["x"])
    questions = server.take()
    assert len([name for name, _ in questions if "manifests" in name]) == 1
    # Nobody asks again for what never changes.
    assert np.array_equal(in_time(server, 2, lambda: group["x"][5]), expected["x"][5])
    assert all("chunks" in name for name, _ in server.take())


def refer(repo, name, shape, chunk, chunks, **options):
    """An array of whole numbers with 4 bytes, whose chunks are in other files."""
    session = repo.writable_session("main")
    group = zarr.open_group(session.store, mode="a")
    group.create_array(name, shape=shape, chunks=chunk, dtype="<i4", compressors=None, filters=None, **options)
    specs = [icechunk.VirtualChunkSpec(list(index), *rest) for index, *rest in chunks]
    session.store.set_virtual_refs(name, specs, validate_containers=False)
    return session.commit("refer")


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("packed", [False, True])
def test_chunks_elsewhere(tmp_path, server, version, packed):
    values = np.arange(4000, dtype="<i4").reshape(100, 40)
    (tmp_path / "files/deep").mkdir(parents=True)
    # Each file has 20 rows behind a head of 10 bytes. The signs of some names have to be packed in an address.
    names = ["a.bin", "deep/b c.bin", "é.bin", "d#1.bin", "e%41.bin"]
    for i, name in enumerate(names):
        (tmp_path / "files" / name).write_bytes(b"0123456789" + values[20 * i : 20 * i + 20].tobytes())
    quoted = ["a.bin", "deep/b%20c.bin", "%C3%A9.bin", "d%231.bin", "e%2541.bin"]
    folder, web = (tmp_path / "files").as_uri() + "/", server / "files/"
    compression = icechunk.ManifestVirtualChunkLocationCompressionConfig(1 if packed else 60000)
    repo = create(
        tmp_path / "a",
        version,
        {folder: None, web: "web"} if version == 2 else {folder: None, web: None},
        virtual_chunk_location_compression=compression,
    )

    def chunks(prefix):
        return [((i, 0), prefix + quoted[i // 4], 10 + i % 4 * 5 * 160, 800) for i in range(20) if i != 7]

    refer(repo, "disk", (100, 40), (5, 40), chunks(folder), fill_value=-1)
    refer(repo, "web", (100, 40), (5, 40), chunks(web))
    if version == 2:
        refer(repo, "named", (100, 40), (5, 40), chunks("vcc://web/"))
    expected = {name: values.copy() for name in ["disk", "web", "named"][: version + 1]}
    for name, all_values in expected.items():
        all_values[35:40] = -1 if name == "disk" else 0
    group = zarr.open_group(repo.readonly_session("main").store, mode="r")
    for name in expected:
        np.testing.assert_array_equal(group[name][:], expected[name])

    for source in [tmp_path / "a", server / "a"]:
        with pytest.raises(PermissionError, match=f"a chunk is in {folder}a.bin, outside of the store. `elsewhere`"):
            torchzarr.open(source)["disk"][:]
        with pytest.raises(PermissionError):
            torchzarr.open(source, elsewhere=folder[:-4])["disk"][:]
        for elsewhere in [
            [folder, web],
            [tmp_path / "files", web[:-1]],
            {folder: True, web: {"block_size": 100}},
            {tmp_path / "files": None, web: tmp_path / "files"},
            {str(tmp_path): None, server / "files": fsspec.get_mapper(server / "files")},
        ]:
            group = torchzarr.open(source, elsewhere=elsewhere)
            for name in expected:
                np.testing.assert_array_equal(group[name][:], expected[name])
                np.testing.assert_array_equal(group[name][38:61, 3], expected[name][38:61, 3])
    again = pickle.loads(pickle.dumps(torchzarr.open(tmp_path / "a", elsewhere=folder)["disk"]))
    np.testing.assert_array_equal(again[:], expected["disk"])
    # Chunks that are neighbours in a file come together.
    group = torchzarr.open(server / "a", elsewhere=web)
    group["web"].attributes, server.take()
    group["web"][:20]
    assert [name for name, _ in server.take() if "files" in name] == ["files/a.bin"]


def test_files_that_have_changed(tmp_path):
    file = tmp_path / "file.bin"
    file.write_bytes(np.arange(10, dtype="<i4").tobytes())
    written = datetime.datetime.fromtimestamp(file.stat().st_mtime + 1, datetime.UTC)
    folder = tmp_path.as_uri() + "/"
    repo = create(tmp_path / "a", containers={folder: None})
    refer(repo, "x", (10,), (5,), [((i,), folder + "file.bin", 20 * i, 20, None, written) for i in range(2)])
    array = torchzarr.open(tmp_path / "a", elsewhere=folder)["x"]
    assert array[:].tolist() == list(range(10))
    os.utime(file, (written.timestamp() + 5,) * 2)
    for again in [array, torchzarr.open(tmp_path / "a", elsewhere=folder)["x"]]:
        with pytest.raises(OSError, match="somebody has changed"):
            again[:]
    os.utime(file, (written.timestamp() - 5,) * 2)
    assert array[:].tolist() == list(range(10))
    file.write_bytes(file.read_bytes()[:-1])
    os.utime(file, (written.timestamp() - 5,) * 2)
    assert array[:5].tolist() == list(range(5))
    with pytest.raises(OSError, match="too short"):
        array[:]
    file.unlink()
    with pytest.raises(OSError, match="there is no such file"):
        array[:]


def test_files_that_are_gone(tmp_path):
    make(tmp_path / "a", inline=0)
    for name in ["chunks", "manifests", "snapshots"]:
        shutil.rmtree(tmp_path / "a" / name)
        with pytest.raises(OSError, match="there is no such file|this file is gone|with the snapshot"):
            torchzarr.open(tmp_path / "a")["x"][:]


def test_damaged_files(tmp_path):
    """Nothing but errors and values comes out of a damaged file. The files have no checksums, so they can be wrong."""
    _, values = make(tmp_path / "a", splitting=splits(a=3), inline=50)
    files = [file for name in ["snapshots", "manifests"] for file in (tmp_path / "a" / name).iterdir()]
    files.append(tmp_path / "a/repo")
    wrong = 0
    for i in range(600):
        file = files[i % len(files)]
        whole = file.read_bytes()
        damaged = bytearray(whole)
        if i % 4 == 0:
            damaged = damaged[: rng.integers(0, len(damaged))]
        else:
            for at in rng.integers(0 if i % 4 == 1 else 39, len(damaged), 3):
                damaged[at] = rng.integers(0, 256)
        file.write_bytes(damaged)
        for snapshot in values:
            try:
                group = torchzarr.open(tmp_path / "a", "numpy", snapshot=snapshot)
                for name in group.arrays:
                    group[name][...]
            except (OSError, KeyError, ValueError, NotImplementedError, MemoryError):
                wrong += 1
        file.write_bytes(whole)
    assert wrong > 300


def test_a_bomb(tmp_path):
    """A small file does not fill the memory."""
    make(tmp_path / "a")
    numcodecs = pytest.importorskip("numcodecs")
    for file in (tmp_path / "a/manifests").iterdir():
        head = file.read_bytes()[:39]
        file.write_bytes(head + bytes(numcodecs.Zstd(19).encode(bytes(1 << 29))))
    with pytest.raises(OSError, match="too many"):
        torchzarr.open(tmp_path / "a")["x"][:]


@pytest.mark.parametrize("known", ["etag", "date"])
def test_files_that_have_changed_on_a_server(tmp_path, server, known):
    """The answers are those of icechunk. A copy can have other dates."""
    file, values = tmp_path / "files/file.bin", np.arange(20, dtype="<i4")
    file.parent.mkdir()
    server.has_dates = True

    def write(seconds, new=values):
        file.write_bytes(new.tobytes())
        os.utime(file, (seconds, seconds))

    write(1_700_000_000)
    is_etag = known == "etag"
    if is_etag:
        checksum = [fsspec.filesystem("http").info(server / "files/file.bin")["ETag"]]
    else:
        checksum = [None, datetime.datetime.fromtimestamp(1_700_000_000, datetime.UTC)]
    web = server / "files/"
    repo = create(tmp_path / "a", containers={web: None})
    refer(repo, "x", (20,), (5,), [((i,), web + "file.bin", 20 * i, 20, *checksum) for i in range(4)])
    arrays = [torchzarr.open(source, elsewhere=web)["x"] for source in (tmp_path / "a", server / "a")]
    server.take()
    for array in arrays:
        assert array[:].tolist() == list(range(20))
        # The question for the date goes out once for all chunks in a file.
        assert len([name for name, _ in server.take() if name.startswith("files")]) == 2
    copies = torchzarr.open(tmp_path / "a", elsewhere={web: file.parent})["x"]
    theirs = zarr.open_group(repo.readonly_session("main").store, mode="r")["x"]
    for seconds, is_changed in [(1_700_000_005, True), (1_600_000_000, is_etag), (1_700_000_000, False)]:
        write(seconds, values + is_changed)
        assert copies[:].tolist() == (values + is_changed).tolist()
        if not is_changed:
            for array in [*arrays, theirs]:
                assert array[:].tolist() == list(range(20))
            continue
        with pytest.raises(icechunk.IcechunkError):
            theirs[:]
        for array in arrays:
            with pytest.raises(OSError, match="somebody has changed since then"):
                array[:]
    # A server that says nothing about its files is no reason to refuse them.
    server.has_dates = False
    assert arrays[0][:].tolist() == list(range(20))
    file.unlink()
    with pytest.raises(OSError, match="there is no such file"):
        arrays[0][:]


def test_addresses_that_lead_out_of_a_folder(tmp_path):
    (tmp_path / "files").mkdir()
    (tmp_path / "secret").write_bytes(bytes(40))
    repo = create(tmp_path / "a", containers={"http://x/": None})
    names = ["../secret", "%2e%2e/secret", "a/../../secret", "a%2f..%2f../secret", "/" + str(tmp_path / "secret")]
    for i, name in enumerate(names):
        refer(repo, f"x{i}", (10,), (10,), [((0,), "http://x/" + name, 0, 40)])
    group = torchzarr.open(tmp_path / "a", elsewhere={"http://x/": tmp_path / "files"})
    for i in range(len(names)):
        with pytest.raises(OSError, match="leads out of its folder"):
            group[f"x{i}"][:]


@pytest.mark.parametrize("seed", range(20))
def test_random_stores(tmp_path, seed):
    """Many commits with random changes, next to icechunk."""
    rng = np.random.default_rng(seed)
    limit = int(rng.choice([0, 60, 512]))
    sizes = {name: int(rng.integers(1, 9)) for name in "abc"}
    repo = create(tmp_path / "a", int(rng.integers(1, 3)), inline=limit, splitting=splits(**sizes))
    paths = ["x", "y", "g/x", "g/g/z", "c", "g/c", "1/c/2"]
    for _ in range(rng.integers(1, 8)):
        session = repo.writable_session("main")
        root = zarr.open_group(session.store, mode="a")
        for _ in range(rng.integers(1, 6)):
            path = str(rng.choice(paths))
            if path not in root:
                shape = tuple(int(n) for n in rng.integers(1, 30, rng.integers(1, 4)))
                chunks = tuple(int(n) for n in rng.integers(1, 9, len(shape)))
                options = {"dimension_names": list("abc"[: len(shape)]), "fill_value": int(rng.integers(0, 3))}
                if rng.random() < 0.3:
                    options["shards"] = tuple(3 * n for n in chunks)
                root.create_array(path, shape=shape, chunks=chunks, dtype=str(rng.choice(["i2", "f4"])), **options)
            elif rng.random() < 0.15:
                del root[path]
                continue
            array = root[path]
            for _ in range(rng.integers(0, 4)):
                part = tuple(slice(*sorted(rng.integers(0, n + 1, 2))) for n in array.shape)
                array[part] = rng.integers(0, 3)
            if rng.random() < 0.2:
                array.resize(tuple(int(n) for n in rng.integers(1, 30, array.ndim)))
        session.commit("x", allow_empty=True)
    for snapshot in repo.ancestry(branch="main"):
        try:
            root = zarr.open_group(repo.readonly_session(snapshot_id=snapshot.id).store, mode="r")
        except FileNotFoundError:
            continue
        group = torchzarr.open(tmp_path / "a", snapshot=snapshot.id)
        for path in paths:
            assert (path in group) == (path in root)
            if path in root:
                expected = root[path][:]
                np.testing.assert_array_equal(group[path][:], expected)
                rows = rng.integers(0, len(expected), 5)
                np.testing.assert_array_equal(group[path][rows], expected[rows])


def test_example_in_a_folder_of_anybody(tmp_path, monkeypatch):
    """A path relative to where the program runs."""
    make(tmp_path / "a")
    monkeypatch.chdir(tmp_path)
    assert torchzarr.open(pathlib.Path("a")).keys() == torchzarr.open("a").keys()
