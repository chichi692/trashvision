"""Serial replacement for ``multiprocessing.pool.ThreadPool``.

This sandbox denies named-pipe creation, so ``multiprocessing.pool.ThreadPool``
(which builds a SimpleQueue on top of a pipe) raises ``PermissionError`` on
init.  Ultralytics uses it only to parallelise label scanning / image loading,
so a synchronous drop-in is functionally equivalent, just single-threaded.

Import this module *before* ultralytics to take effect.
"""

from __future__ import annotations

import multiprocessing.pool as _mp_pool


class SerialPool:
    def __init__(self, processes=None, *args, **kwargs):
        self.processes = processes

    # -- worker API -----------------------------------------------------
    def map(self, func, iterable, chunksize=None):
        return [func(item) for item in iterable]

    def starmap(self, func, iterable, chunksize=None):
        return [func(*args) for args in iterable]

    def imap(self, func, iterable, chunksize=None):
        return [func(item) for item in iterable]

    def imap_unordered(self, func, iterable, chunksize=None):
        return [func(item) for item in iterable]

    def apply(self, func, args=(), kwds=None):
        return func(*args, **(kwds or {}))

    def apply_async(self, func, args=(), kwds=None, callback=None):
        result = func(*args, **(kwds or {}))
        if callback:
            callback(result)
        return _Immediate(result)

    # -- lifecycle ------------------------------------------------------
    def close(self):
        pass

    def join(self):
        pass

    def terminate(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


class _Immediate:
    def __init__(self, value):
        self._value = value

    def get(self, timeout=None):
        return self._value

    def ready(self):
        return True

    def successful(self):
        return True


def install() -> None:
    _mp_pool.ThreadPool = SerialPool
