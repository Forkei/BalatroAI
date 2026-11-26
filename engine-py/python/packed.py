"""Helpers for the packed array API of ``balatro_env.BalatroVecEnv``.

``step_arrays`` / ``reset_arrays`` write the whole batch into four persistent
packed buffers (see ``env_spec()["PACKED"]`` for the authoritative layout):

====== ======= ============ ==========================================
buffer dtype   shape        content
====== ======= ============ ==========================================
obs_f  float32 [N, OBS_F]   the 16 float obs arrays (10 v3 + 6 v4), side by side
obs_i  int64   [N, OBS_I]   the 5 id arrays
mask_b uint8   [N, MASK_B]  the 11 bool masks (0/1)
mask_i int32   [N, MASK_I]  select_bounds (2x2) + use_target_bounds (4x2)
====== ======= ============ ==========================================

This module turns packed buffers -- numpy arrays OR torch tensors, on any
device -- into the SAME dict-of-arrays the policy consumes today (same keys and
shapes as the dict API's obs / mask dicts), without copying where possible:

* float / id obs fields: zero-copy strided VIEWS of the packed buffer
  (``buf[:, off:off+len]`` reshaped to ``[N, *shape]``; same dtype). A view is
  not C-contiguous (row stride = OBS_F); ``.contiguous()`` if a kernel needs it.
* bool masks: zero-copy ``uint8 -> bool`` reinterpretation of the slice (the
  buffer only ever holds 0/1).
* integer bounds (``select_bounds``, ``use_target_bounds``): the buffer is
  int32; the policy's ``to_torch`` casts them to int64, so by default they are
  converted with ONE small copy (``int_dtype=torch.int64`` / ``np.int64``).
  Pass ``int_dtype=None`` to keep zero-copy int32 views.

Nothing here hardcodes an offset: everything is read from ``env_spec()``.
"""

from __future__ import annotations

import balatro_env as be

try:  # torch is optional for the numpy-only paths
    import torch
except Exception:  # pragma: no cover
    torch = None

import numpy as np

PACKED = be.env_spec()["PACKED"]
OBS_F: int = PACKED["OBS_F"]
OBS_I: int = PACKED["OBS_I"]
MASK_B: int = PACKED["MASK_B"]
MASK_I: int = PACKED["MASK_I"]
MAX_TGT: int = PACKED["MAX_TGT"]

# dtype per buffer (numpy names, as exported by the engine)
_NP_DTYPES = {k: np.dtype(v) for k, v in PACKED["dtypes"].items()}
# per-env output vectors in the order the engine exports them
PER_ENV = tuple(PACKED["per_env"])


def _is_torch(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def _field(buf, fs: dict):
    """Slice one field out of a packed [N, K] buffer as [N, *shape] (a view)."""
    off, ln, shape = fs["offset"], fs["len"], tuple(fs["shape"])
    sl = buf[:, off:off + ln]
    if _is_torch(buf):
        return sl.unflatten(1, shape)  # view
    out = sl.reshape((buf.shape[0],) + shape)
    # numpy reshape of a column slice is a view; make that a hard guarantee.
    assert not out.flags.owndata, "numpy copied instead of viewing"
    return out


def obs_dict(obs_f, obs_i) -> dict:
    """Packed obs buffers -> the policy's obs dict (zero-copy views).

    Keys / shapes / dtypes identical to the dict API's obs batch:
    hand [N,16,26] f32, jokers_id [N,10] i64, jokers [N,10,16] f32,
    consumables_id [N,4] i64, consumables [N,4,9] f32, shop_id [N,9] i64,
    shop [N,9,14] f32, pack_id [N,5] i64, pack [N,5,26] f32,
    pack_effect [N,5,6] f32, deck_remaining [N,52] f32, deck_aux [N,19] f32,
    deck_mods [N,40,26] f32, global [N,GLOBAL_LEN] f32, global_ids [N,4] i64,
    plus the obs-v4 fields (zero unless ``obs_version=4``): sub_play [N,637,12],
    g_pv [N,24], shop_x [N,9,4], pack_x [N,5,4], jokers_x [N,10,8], g_x [N,40]
    (the policy ignores keys it does not know).
    """
    d = {}
    for name, fs in PACKED["obs_f"].items():
        d[name] = _field(obs_f, fs)
    for name, fs in PACKED["obs_i"].items():
        d[name] = _field(obs_i, fs)
    return d


def mask_dict(mask_b, mask_i, int_dtype="int64") -> dict:
    """Packed mask buffers -> the policy's mask dict.

    Bool masks are zero-copy ``bool`` views of the uint8 buffer. The two
    integer-bound arrays (select_bounds [N,2,2], use_target_bounds [N,4,2])
    are cast to ``int_dtype`` (default int64, what ``to_torch`` produces for
    the policy; one tiny copy); ``int_dtype=None`` leaves them int32 views.
    """
    d = {}
    torch_buf = _is_torch(mask_b)
    for name, fs in PACKED["mask_b"].items():
        v = _field(mask_b, fs)
        d[name] = v.view(torch.bool) if torch_buf else v.view(np.bool_)
    for name, fs in PACKED["mask_i"].items():
        v = _field(mask_i, fs)
        if int_dtype is not None:
            if torch_buf:
                dt = getattr(torch, int_dtype) if isinstance(int_dtype, str) else int_dtype
                v = v.to(dt)
            else:
                v = v.astype(int_dtype)
        d[name] = v
    return d


def unpack(buffers: dict, int_dtype="int64") -> tuple[dict, dict]:
    """``(obs_dict, mask_dict)`` from a buffers dict (``vec.buffers()`` or the
    torch-side dict from :func:`alloc_buffers`)."""
    return (obs_dict(buffers["obs_f"], buffers["obs_i"]),
            mask_dict(buffers["mask_b"], buffers["mask_i"], int_dtype))


def alloc_buffers(n: int, pin_memory: bool = True, device: str = "cpu"):
    """Allocate the 14 output buffers as torch tensors.

    Returns ``(tensors, arrays)``: ``tensors`` is the dict of torch tensors
    (pinned if ``pin_memory`` and CUDA is available, so ``.to(cuda,
    non_blocking=True)`` is a true async DMA) and ``arrays`` the dict of
    zero-copy numpy views to hand to ``vec.bind_buffers(arrays)``. KEEP
    ``tensors`` alive as long as the env is bound (the env also holds a
    reference to the numpy views, which keep the tensor storage alive; the
    tensors must not be resized, ``resize_``/``set_`` or ``share_memory_``-ed).
    """
    assert torch is not None, "alloc_buffers needs torch"
    shapes = {"obs_f": (n, OBS_F), "obs_i": (n, OBS_I), "mask_b": (n, MASK_B),
              "mask_i": (n, MASK_I)}
    shapes.update({k: (n,) for k in PER_ENV})
    pin = pin_memory and torch.cuda.is_available()
    tensors, arrays = {}, {}
    for k, shp in shapes.items():
        t = torch.zeros(shp, dtype=getattr(torch, str(_NP_DTYPES[k])), device=device)
        if pin:
            t = t.pin_memory()
        tensors[k] = t
        arrays[k] = t.numpy()
    return tensors, arrays


def actions_to_arrays(out: dict):
    """Policy output (torch) -> the five contiguous int64 numpy arrays that
    ``step_arrays`` takes, with ONE device->host transfer.

    ``out`` is what ``policy.act`` returns (a_type, a_sub, a_ptr, a_tgt [N,3],
    a_ntgt). ``a_type < 0`` rows are the fallback rows.
    """
    cols = torch.cat([out["a_type"][:, None], out["a_sub"][:, None],
                      out["a_ptr"][:, None], out["a_ntgt"][:, None],
                      out["a_tgt"]], dim=1).to(torch.int64).cpu().numpy()
    a_type = np.ascontiguousarray(cols[:, 0])
    a_sub = np.ascontiguousarray(cols[:, 1])
    a_ptr = np.ascontiguousarray(cols[:, 2])
    a_ntgt = np.ascontiguousarray(cols[:, 3])
    a_tgt = np.ascontiguousarray(cols[:, 4:4 + MAX_TGT])
    return a_type, a_sub, a_ptr, a_tgt, a_ntgt
