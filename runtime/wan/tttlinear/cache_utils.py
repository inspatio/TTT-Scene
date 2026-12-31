from collections.abc import MutableMapping


class FSDPOpaqueCache(MutableMapping):
    """Mutable cache whose tensor values must retain identity across FSDP calls.

    FSDP mixed precision recursively casts tensors stored in builtin containers,
    creating temporary copies of FP32 recurrent states. This custom mapping is
    intentionally neither a dict nor a dataclass, so FSDP passes it through
    without traversing its values.
    """

    def __init__(self, values=None):
        self._values = {} if values is None else values

    def __getitem__(self, key):
        return self._values[key]

    def __setitem__(self, key, value):
        self._values[key] = value

    def __delitem__(self, key):
        del self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __repr__(self):
        return f"{type(self).__name__}({self._values!r})"
