"""Reads arrays of Zarr, and parts of them, straight into tensors of PyTorch and JAX.

>>> import torchzarr
>>> store = torchzarr.open("weather.zarr")       # nothing is read yet
>>> store["temperature"][1000:1016]              # a tensor, and only the chunks that it touches are unpacked
>>> store.read(["temperature", "wind"], [7, 3])  # the same times of several arrays, as a dict
>>> store["temperature"].crops([[0, 90, 20], [7, 0, 3]], (128, 128))
"""

from ._native import Array, Dataset, Group, keep_unpacked, open

__all__ = ["Array", "Dataset", "Group", "keep_unpacked", "open"]
