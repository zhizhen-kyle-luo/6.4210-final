"""Reuse one torch view per SAPIEN GPU buffer instead of building a new one on every access

ManiSkill reads and writes the GPU sim state through px.cuda_*.torch() on every pose, velocity and joint access,
and each call goes through torch.as_tensor(__cuda_array_interface__), which leaks ~320 bytes per call in
torch 2.15. The buffers are fixed for the life of the GPU system, so a view built once per
(address, shape, strides, dtype) aliases exactly the memory a fresh one would
"""

import sapien

_build_view = sapien.pysapien.CudaArray.torch
_views = {}


def _cached_view(self):
    cai = self.__cuda_array_interface__
    key = (cai["data"][0], cai["shape"], cai["strides"], cai["typestr"])
    view = _views.get(key)
    if view is None:
        view = _views[key] = _build_view(self)
    return view


sapien.pysapien.CudaArray.torch = _cached_view
