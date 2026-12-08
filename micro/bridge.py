"""Single-owner binding to the native prefix index."""

import ctypes as c
from pathlib import Path

Key = c.c_uint64
Ptr = c.POINTER(Key)
Handle = c.c_void_p


class Index:
    def __init__(self, library, capacity):
        if capacity < 0:
            raise ValueError("negative capacity")
        self.lib = c.CDLL(str(Path(library).resolve()))
        for name, args, result in [
            ("create", [c.c_size_t], Handle),
            ("destroy", [Handle], None),
            ("acquire", [Handle, Key, Ptr, c.c_size_t], c.c_longlong),
            ("release", [Handle, Key], c.c_int),
            ("publish", [Handle, Ptr, c.c_size_t, Ptr, c.c_size_t], c.c_longlong),
        ]:
            fn = getattr(self.lib, "pb_" + name)
            fn.argtypes = args
            fn.restype = result
        self.output = (Key * capacity)()
        self.handle = self.lib.pb_create(capacity)
        if not self.handle:
            raise MemoryError()

    def close(self):
        if self.handle:
            self.lib.pb_destroy(self.handle)
            self.handle = None

    def acquire(self, request, path):
        if not self.handle:
            raise RuntimeError("closed")
        n = self.lib.pb_acquire(
            self.handle, request, (Key * len(path))(*path), len(path)
        )
        if n < 0:
            raise RuntimeError("native acquire failed")
        return n

    def release(self, request):
        if not self.handle or self.lib.pb_release(self.handle, request) != 1:
            raise RuntimeError("unknown reader")

    def publish(self, path):
        if not self.handle:
            raise RuntimeError("closed")
        n = self.lib.pb_publish(
            self.handle,
            (Key * len(path))(*path),
            len(path),
            self.output,
            len(self.output),
        )
        if n < 0:
            raise RuntimeError("native publication failed")
        return set(self.output[:n])
