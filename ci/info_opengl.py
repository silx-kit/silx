#!/usr/bin/env python
"""Print information about the OpenGL implementation used through Qt and PyOpenGL.

Use QT_LOGGING_RULES="qt.qpa.gl=true" to get Qt's OpenGL selection logs.
"""

import ctypes
import os
import sys


def print_loaded_modules(keywords=("opengl", "gallium", "qt", "msvcp", "vcruntime")):
    """Print loaded DLLs whose name contains one of the keywords (Windows only)"""
    if sys.platform != "win32":
        return

    from ctypes import wintypes

    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModules.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.HMODULE),
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.GetModuleFileNameW.argtypes = [
        wintypes.HMODULE,
        wintypes.LPWSTR,
        wintypes.DWORD,
    ]

    process = kernel32.GetCurrentProcess()
    modules = (wintypes.HMODULE * 2048)()
    needed = wintypes.DWORD()
    if not psapi.EnumProcessModules(
        process, modules, ctypes.sizeof(modules), ctypes.byref(needed)
    ):
        print("EnumProcessModules failed:", ctypes.get_last_error())
        return

    count = min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(modules))
    buffer = ctypes.create_unicode_buffer(1024)
    print("Loaded modules:")
    for module in modules[:count]:
        kernel32.GetModuleFileNameW(module, buffer, len(buffer))
        filename = buffer.value
        if any(k in os.path.basename(filename).lower() for k in keywords):
            print(f"  {filename}")
    print("")


print("Python executable:", sys.executable)
for name in ("QT_API", "QT_OPENGL", "QT_OPENGL_DLL", "QT_LOGGING_RULES", "PATH"):
    print(f"{name}: {os.environ.get(name)}")
print("")

from silx.gui import qt  # noqa: E402

print(f"Qt binding: {qt.BINDING}, Qt version: {qt.qVersion()}")
app = qt.QApplication([])
print("Qt platform:", app.platformName())

surface = qt.QOffscreenSurface()
surface.create()
context = qt.QOpenGLContext()
if not context.create():
    print("ERROR: Cannot create Qt OpenGL context")
elif not context.makeCurrent(surface):
    print("ERROR: Cannot make Qt OpenGL context current")
else:
    print("Qt OpenGL context:")
    print("  isOpenGLES:", context.isOpenGLES())
    fmt = context.format()
    print(f"  format version: {fmt.majorVersion()}.{fmt.minorVersion()}")
    print("  openGLModuleType:", qt.QOpenGLContext.openGLModuleType())

    try:
        from OpenGL import GL
    except Exception as e:
        print("ERROR: Cannot import PyOpenGL:", e)
    else:
        print("PyOpenGL in Qt context:")
        for name in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION"):
            try:
                value = GL.glGetString(getattr(GL, name))
            except Exception as e:
                value = f"ERROR: {e}"
            print(f"  {name}: {value}")
    context.doneCurrent()
print("")

print_loaded_modules()
