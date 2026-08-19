from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MouseClick:
    x: int
    y: int
    timestamp: float


class GlobalMouseListener:
    """Minimal Windows low-level mouse hook that only records left-button releases."""

    def __init__(self) -> None:
        self._events: queue.SimpleQueue[MouseClick] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._hook = None
        self._callback = None

    @property
    def supported(self) -> bool:
        return sys.platform == "win32"

    def start(self) -> None:
        if not self.supported or (self._thread and self._thread.is_alive()):
            return
        self._thread = threading.Thread(
            target=self._run_windows, name="mouse-click-hook", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        if self._thread_id is not None and self.supported:
            import ctypes

            ctypes.windll.user32.PostThreadMessageW(self._thread_id, 0x0012, 0, 0)
        if self._thread:
            self._thread.join(timeout=1.0)
        self._thread = None
        self._thread_id = None

    def poll(self) -> list[MouseClick]:
        events: list[MouseClick] = []
        while True:
            try:
                events.append(self._events.get_nowait())
            except queue.Empty:
                return events

    def _run_windows(self) -> None:
        import ctypes
        from ctypes import wintypes

        class MouseHookData(ctypes.Structure):
            _fields_ = [
                ("point", wintypes.POINT),
                ("mouse_data", wintypes.DWORD),
                ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD),
                ("extra_info", ctypes.c_void_p),
            ]

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        lresult_type = ctypes.c_ssize_t
        hook_handle_type = ctypes.c_void_p
        callback_type = ctypes.WINFUNCTYPE(
            lresult_type, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM
        )
        # ctypes assumes 32-bit C integers when prototypes are omitted. LPARAM,
        # WPARAM, HHOOK and LRESULT are pointer-sized on 64-bit Windows; the
        # implicit conversion truncated the hook payload and flooded stderr.
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int,
            callback_type,
            wintypes.HINSTANCE,
            wintypes.DWORD,
        ]
        user32.SetWindowsHookExW.restype = hook_handle_type
        user32.CallNextHookEx.argtypes = [
            hook_handle_type,
            ctypes.c_int,
            wintypes.WPARAM,
            wintypes.LPARAM,
        ]
        user32.CallNextHookEx.restype = lresult_type
        user32.UnhookWindowsHookEx.argtypes = [hook_handle_type]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG),
            wintypes.HWND,
            wintypes.UINT,
            wintypes.UINT,
        ]
        user32.GetMessageW.restype = wintypes.BOOL
        self._thread_id = int(kernel32.GetCurrentThreadId())

        def callback(code: int, message: int, data_pointer: int) -> int:
            if code >= 0 and message == 0x0202:
                data = ctypes.cast(data_pointer, ctypes.POINTER(MouseHookData)).contents
                self._events.put(MouseClick(data.point.x, data.point.y, time.time()))
            return user32.CallNextHookEx(self._hook, code, message, data_pointer)

        self._callback = callback_type(callback)
        self._hook = user32.SetWindowsHookExW(14, self._callback, None, 0)
        if not self._hook:
            return
        message = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(message))
            user32.DispatchMessageW(ctypes.byref(message))
        user32.UnhookWindowsHookEx(self._hook)
        self._hook = None
        self._callback = None
