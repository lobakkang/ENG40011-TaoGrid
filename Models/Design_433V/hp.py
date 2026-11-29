"""Raises this process to high priority when TAOGRID_HIGH_PRIORITY is set (worker laptop, see jobq.py)."""
import os

if os.environ.get("TAOGRID_HIGH_PRIORITY") and os.name == "nt":
    import ctypes
    _k32 = ctypes.windll.kernel32
    _k32.GetCurrentProcess.restype = ctypes.c_void_p
    _k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    _k32.SetPriorityClass(_k32.GetCurrentProcess(), 0x80)
