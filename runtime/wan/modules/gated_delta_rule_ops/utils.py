from functools import wraps

import torch
import triton
import triton.language as tl
try:
    from torch.amp import custom_bwd, custom_fwd
    _CUSTOM_AMP_HAS_DEVICE_TYPE = True
except ImportError:
    from torch.cuda.amp import custom_bwd, custom_fwd
    _CUSTOM_AMP_HAS_DEVICE_TYPE = False


def contiguous(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        args = tuple(arg.contiguous() if hasattr(arg, "contiguous") else arg for arg in args)
        kwargs = {
            key: value.contiguous() if hasattr(value, "contiguous") else value
            for key, value in kwargs.items()
        }
        return fn(*args, **kwargs)

    return wrapper


@triton.jit
def safe_exp(x):
    return tl.exp(x.to(tl.float32))


def tensor_cache(fn):
    return fn


def autocast_custom_fwd(fn):
    if _CUSTOM_AMP_HAS_DEVICE_TYPE:
        return custom_fwd(device_type="cuda")(fn)
    return custom_fwd(fn)


def autocast_custom_bwd(fn):
    if _CUSTOM_AMP_HAS_DEVICE_TYPE:
        return custom_bwd(device_type="cuda")(fn)
    return custom_bwd(fn)


def chunk_local_cumsum(x, chunk_size, reverse=False, offsets=None, head_first=True):
    if offsets is not None:
        raise NotImplementedError("local chunk_local_cumsum only supports offsets=None")
    if not head_first:
        raise NotImplementedError("local chunk_local_cumsum only supports head_first=True")
    original_len = x.shape[-1]
    pad_len = (-original_len) % chunk_size
    if pad_len:
        x = torch.nn.functional.pad(x, (0, pad_len))
    x = x.reshape(*x.shape[:-1], -1, chunk_size)
    if reverse:
        x = x.flip(-1).cumsum(-1).flip(-1)
    else:
        x = x.cumsum(-1)
    x = x.reshape(*x.shape[:-2], -1)
    return x[..., :original_len]
