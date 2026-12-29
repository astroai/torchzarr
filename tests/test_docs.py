"""The examples of the README and the guide work, and the stubs have everything."""

import ast
import functools
import multiprocessing
import pathlib
import re

import numpy as np
import pytest
import torch
import zarr

import torchzarr

ROOT = pathlib.Path(__file__).parents[1]


@pytest.mark.parametrize("page", ["README.md", "docs/guide.md"])
def test_examples(page, tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    group = zarr.open_group(tmp_path / "weather.zarr", mode="w")
    shape, names = ((64, 721, 1440) if page == "README.md" else (24, 40, 50)), ["time", "lat", "lon"]
    for name in ("t2m", "u10"):
        values = np.broadcast_to(rng.normal(size=shape[1:]).astype("f4"), shape)
        group.create_array(name, data=values, chunks=(1, *shape[1:]), dimension_names=names)
    options = {"attributes": {"scale_factor": 0.01, "add_offset": 290.0}, "fill_value": -32768}
    group.create_array("sst", data=rng.integers(-500, 500, (3, 8, 9)).astype("i2"), **options)
    group.create_array("time", data=np.arange(shape[0]), attributes={"units": "hours since 1900-01-01"})
    monkeypatch.chdir(tmp_path)
    # The workers of the loader know the class of the example only if they are copies of this process.
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("this system has no copies of processes")
    loader = functools.partial(torch.utils.data.DataLoader, multiprocessing_context="fork")
    monkeypatch.setattr(torch.utils.data, "DataLoader", loader)
    names = {}
    for example in re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.S):
        # What a comment behind an expression says is what it gives, as far as it is Python.
        for part in ast.parse(example).body:
            lines = "\n".join(example.splitlines()[part.lineno - 1 : part.end_lineno])
            if not isinstance(part, ast.Expr):
                exec(compile(ast.Module([part], []), page, "exec"), names)
                continue
            found = eval(compile(ast.Expression(part.value), page, "eval"), names)
            try:
                wanted = ast.literal_eval(lines.partition("  # ")[2])
            except (SyntaxError, ValueError):
                continue
            assert wanted in (found, getattr(found, "shape", None)), lines


def test_stubs():
    stubs = ast.parse((ROOT / "python/torchzarr/_native.pyi").read_text(encoding="utf-8"))
    for part in stubs.body:
        if isinstance(part, ast.ClassDef):
            stub = {each.name for each in part.body if isinstance(each, ast.FunctionDef)}
            real = {name for name in vars(getattr(torchzarr, part.name)) if not name.startswith("_")}
            assert real == {name for name in stub if not name.startswith("_")}, part.name
            assert all(hasattr(getattr(torchzarr, part.name), name) for name in stub)
    assert set(torchzarr.__all__) == {part.name for part in stubs.body if hasattr(part, "name")}
