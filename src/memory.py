"""Hand freed memory back to the operating system.

Python keeps memory it has freed so it can reuse it, which made the app look much
bigger than it was. Streamlit Cloud gives the app about 1 GB and restarts it when it
goes over, so after big steps (preparing features, training a model) we release it.
"""

import ctypes
import gc
import sys


def release_memory() -> None:
    """Free unused Python objects, then return unused heap memory to the OS (Linux only)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass  # not glibc (for example Alpine): nothing to do
