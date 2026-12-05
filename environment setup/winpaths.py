"""Let Linux/WSL Python accept Windows-style paths ("C:\\Users\\me\\x.png" or "C:/Users/me/x.png").

Translates a leading drive letter to the WSL mount (C:\\foo\\bar -> /mnt/c/foo/bar) inside the common
file APIs, so notebooks written with Windows paths run unchanged in the WSL kernel.

Active only on Linux, and only in the environment where it is installed (see install_winpaths.sh).
Disable by setting the environment variable WINPATHS=0.
Covered: open(), os.* file functions (stat, listdir, scandir, walk, makedirs, remove, rename, ...),
os.path.exists/isfile/isdir/abspath/realpath, pathlib, glob, shutil, cv2.imread/imwrite/VideoCapture,
and anything built on those (joblib, numpy.load/save, PIL, pickle).
NOT covered: TensorFlow's own file layer (tf.io.gfile, image_dataset_from_directory) - pass it
winpaths.fix(path) yourself.
"""
import builtins
import functools
import os
import sys

_installed = False


def fix(p):
    """Return p with a leading Windows drive letter mapped to /mnt/<drive>/ (else p unchanged)."""
    if isinstance(p, os.PathLike):
        try:
            p = os.fspath(p)
        except Exception:
            return p
    if isinstance(p, str) and len(p) >= 3 and p[1] == ":" and p[0].isalpha() and p[2] in "\\/":
        return "/mnt/" + p[0].lower() + "/" + p[3:].replace("\\", "/")
    return p


def _wrap1(func):
    """Wrap a function whose first argument is a path."""
    @functools.wraps(func)
    def inner(path=".", *a, **k):
        return func(fix(path), *a, **k)
    return inner


def _wrap2(func):
    """Wrap a function whose first two arguments are paths (rename/replace/copy...)."""
    @functools.wraps(func)
    def inner(src, dst, *a, **k):
        return func(fix(src), fix(dst), *a, **k)
    return inner


def install():
    global _installed
    if _installed or not sys.platform.startswith("linux") or os.environ.get("WINPATHS") == "0":
        return
    _installed = True

    # open()
    _open = builtins.open

    @functools.wraps(_open)
    def open_(file, *a, **k):
        return _open(fix(file) if not isinstance(file, int) else file, *a, **k)
    builtins.open = open_

    # os
    for name in ("stat", "lstat", "listdir", "scandir", "mkdir", "makedirs", "remove", "unlink",
                 "rmdir", "removedirs", "access", "chdir", "utime", "chmod", "readlink", "walk"):
        if hasattr(os, name):
            setattr(os, name, _wrap1(getattr(os, name)))
    for name in ("rename", "replace", "symlink", "link"):
        if hasattr(os, name):
            setattr(os, name, _wrap2(getattr(os, name)))

    # os.path (posixpath): exists/isfile/isdir/... go through os.stat above; abspath & friends do not
    import posixpath
    for name in ("abspath", "realpath", "exists", "lexists", "isfile", "isdir", "islink", "getsize",
                 "getmtime", "getctime", "getatime"):
        if hasattr(posixpath, name):
            setattr(posixpath, name, _wrap1(getattr(posixpath, name)))
    os.path = posixpath

    # glob (patterns are split on '/', so translate the whole pattern first)
    import glob as _glob
    _g, _ig = _glob.glob, _glob.iglob

    @functools.wraps(_g)
    def glob_(pathname, *a, **k):
        return _g(fix(pathname), *a, **k)

    @functools.wraps(_ig)
    def iglob_(pathname, *a, **k):
        return _ig(fix(pathname), *a, **k)
    _glob.glob, _glob.iglob = glob_, iglob_

    # shutil
    import shutil
    for name in ("copy", "copy2", "copyfile", "copytree", "move"):
        setattr(shutil, name, _wrap2(getattr(shutil, name)))
    for name in ("rmtree", "disk_usage"):
        setattr(shutil, name, _wrap1(getattr(shutil, name)))

    # cv2 (C library: does not go through Python's open)
    try:
        import cv2
        _imread, _imwrite, _vc = cv2.imread, cv2.imwrite, cv2.VideoCapture

        def imread(filename, *a, **k):
            return _imread(fix(filename), *a, **k)

        def imwrite(filename, img, *a, **k):
            return _imwrite(fix(filename), img, *a, **k)

        def VideoCapture(src=0, *a, **k):
            return _vc(fix(src) if isinstance(src, (str, os.PathLike)) else src, *a, **k)
        cv2.imread, cv2.imwrite, cv2.VideoCapture = imread, imwrite, VideoCapture
    except Exception:
        pass
