"""Reads and writes arrays of Zarr, and parts of them, with tensors of PyTorch and JAX.

>>> import torchzarr
>>> store = torchzarr.open("weather.zarr")       # nothing is read yet
>>> store["temperature"][1000:1016]              # a tensor, and only the chunks that it touches are unpacked
>>> store.read(["temperature", "wind"], [7, 3])  # the same times of several arrays, as a dict
>>> store["temperature"].crops([[0, 90, 20], [7, 0, 3]], (128, 128))
>>> store = torchzarr.create("results.zarr")
>>> store.create_array("mask", torch.zeros(1000, 512, 512), chunks=(1, 256, 256), codecs="blosc")
"""

from ._native import Array, Dataset, Group, create, create_array, keep_unpacked, open

__all__ = ["Array", "Dataset", "Group", "create", "create_array", "keep_unpacked", "open"]
