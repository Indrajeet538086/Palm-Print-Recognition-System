#!/usr/bin/env python3
"""One-script environment setup for the Palm-print notebooks (Windows, Linux, macOS, WSL).

Run it with ANY Python 3.8+ (standard library only):

    python setup_environment.py            # Windows: py setup_environment.py
    python setup_environment.py --help     # options

What it does
  1. Finds a compatible Python (3.10-3.11; 3.11 preferred). If none is installed it downloads one
     with `uv` (no admin rights needed).
  2. Creates a virtual environment (default: ROI/.venv, or ~/venvs/palm_common if the path is too long
     for Windows).
  3. Installs everything in requirements_common.txt (TensorFlow, MediaPipe, OpenCV, Jupyter, ...).
  4. Registers a Jupyter kernel called "Palm (common)".
  5. On WSL, installs winpaths.py so notebooks written with C:\\... paths work unchanged.
  6. Runs fix_paths.py so the notebooks' hard-coded paths point at wherever you put the project.
  7. Verifies every package imports and tells you exactly what to do if something is blocked.
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # ROI/environment setup
ROI = HERE.parent                               # the notebooks live here
REQ = HERE / "requirements_common.txt"
KERNEL_NAME = "palm-common"
KERNEL_TITLE = "Palm (common)"
OK_VERSIONS = [(3, 11), (3, 10)]  # in order of preference (tensorflow 2.15 supports 3.9-3.11 only)
TARGET = "3.11"
IS_WIN = os.name == "nt"
IS_WSL = sys.platform.startswith("linux") and "microsoft" in platform.release().lower()
VERIFY = ["numpy", "scipy", "pandas", "cv2", "mediapipe", "tensorflow", "sklearn", "seaborn",
          "matplotlib", "joblib", "PIL", "customtkinter", "ipykernel", "jupyter_core"]


def say(msg=""):
    print(msg, flush=True)


def step(n, text):
    say(f"\n[{n}] {text}")


def run(cmd, **kw):
    say("    $ " + " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], **kw)


def py_version(exe):
    try:
        out = subprocess.run([str(exe), "-c", "import sys;print('%d.%d'%sys.version_info[:2])"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        major, minor = out.split(".")
        return int(major), int(minor)
    except Exception:
        return None


def find_python(want):
    """Return a python executable whose version is in OK_VERSIONS (or the requested one)."""
    wanted = [tuple(int(x) for x in want.split("."))] if want else OK_VERSIONS
    cands = []
    if IS_WIN and shutil.which("py"):
        for v in wanted:
            r = subprocess.run(["py", f"-{v[0]}.{v[1]}", "-c", "import sys;print(sys.executable)"],
                               capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                cands.append(r.stdout.strip())
    for v in wanted:
        for name in (f"python{v[0]}.{v[1]}", f"python{v[0]}.{v[1]}.exe"):
            p = shutil.which(name)
            if p:
                cands.append(p)
    cands += [sys.executable, shutil.which("python3") or "", shutil.which("python") or ""]
    for c in cands:
        if c and py_version(c) in wanted:
            return c
    return None


def bootstrap_uv_python(version):
    """No suitable Python installed: use uv to fetch one. Returns the python executable path."""
    say("    No Python 3.10 or 3.11 found - downloading one with uv (no admin rights needed).")
    tool = Path(tempfile.mkdtemp(prefix="palm_uv_"))
    run([sys.executable, "-m", "venv", tool / "v"], check=True)
    vpy = tool / "v" / ("Scripts" if IS_WIN else "bin") / ("python.exe" if IS_WIN else "python")
    run([vpy, "-m", "pip", "install", "-q", "uv"], check=True)
    run([vpy, "-m", "uv", "python", "install", version], check=True)
    out = subprocess.run([str(vpy), "-m", "uv", "python", "find", version], capture_output=True, text=True)
    exe = out.stdout.strip().splitlines()[-1] if out.stdout.strip() else ""
    if not exe or py_version(exe) is None:
        raise SystemExit("Could not obtain Python " + version + " via uv. Install Python 3.11 from python.org and rerun.")
    return exe


def long_paths_enabled():
    if not IS_WIN:
        return True
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            return winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1
    except Exception:
        return False


def choose_venv_dir(arg):
    if arg:
        return Path(arg).expanduser().resolve()
    default = ROI / ".venv"
    # TensorFlow has paths ~170 chars deep inside site-packages; Windows MAX_PATH is 260.
    if IS_WIN and len(str(default)) > 80 and not long_paths_enabled():
        alt = Path.home() / "venvs" / "palm_common"
        say(f"    Project path is long ({len(str(default))} chars) and Windows long-paths are off,")
        say(f"    so the environment goes to the shorter {alt} instead.")
        return alt
    return default


def venv_python(venv):
    return venv / ("Scripts/python.exe" if IS_WIN else "bin/python")


def install_winpaths(vpy):
    """On WSL, let notebooks that use C:\\ paths run unchanged."""
    src = HERE / "winpaths.py"
    if not (IS_WSL and src.exists()):
        return False
    sp = subprocess.run([str(vpy), "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                        capture_output=True, text=True).stdout.strip()
    shutil.copy2(src, Path(sp) / "winpaths.py")
    (Path(sp) / "winpaths.pth").write_text("import winpaths; winpaths.install()\n")
    return True


def verify(vpy):
    code = (
        "import importlib,sys,os\n"
        "os.environ['TF_CPP_MIN_LOG_LEVEL']='3'\n"
        f"mods={VERIFY!r}\nbad=[]\n"
        "for m in mods:\n"
        "    try: importlib.import_module(m)\n"
        "    except Exception as e: bad.append((m, type(e).__name__, str(e).splitlines()[-1][:160] if str(e) else ''))\n"
        "for b in bad: print('FAIL|%s|%s|%s'%b)\n"
        "print('DONE|%d'%len(bad))\n"
    )
    r = subprocess.run([str(vpy), "-c", code], capture_output=True, text=True)
    fails = [l.split("|", 3) for l in r.stdout.splitlines() if l.startswith("FAIL|")]
    blocked = "Application Control" in (r.stdout + r.stderr) or any("Application Control" in f[3] for f in fails)
    return fails, blocked, r


def main():
    ap = argparse.ArgumentParser(description="Set up the common environment for the Palm-print notebooks.")
    ap.add_argument("--venv", help="where to create the environment (default: ROI/.venv)")
    ap.add_argument("--python", help="Python version to use, e.g. 3.11 (default: auto)")
    ap.add_argument("--recreate", action="store_true", help="delete the environment first and rebuild it")
    ap.add_argument("--no-kernel", action="store_true", help="skip Jupyter kernel registration")
    ap.add_argument("--no-fix-paths", action="store_true", help="skip rewriting hard-coded paths (fix_paths.py)")
    ap.add_argument("--no-verify", action="store_true", help="skip the final import check")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen, change nothing")
    a = ap.parse_args()

    say("Palm-print notebooks - environment setup")
    say(f"  System : {platform.system()} {platform.release()}{' (WSL)' if IS_WSL else ''} / {platform.machine()}")
    say(f"  Project: {ROI}")
    if not REQ.exists():
        raise SystemExit(f"requirements_common.txt not found next to this script ({REQ}).")

    step(1, "Looking for a compatible Python (3.10-3.11)")
    exe = find_python(a.python)
    if exe:
        say(f"    Using {exe} (Python {'.'.join(map(str, py_version(exe)))})")
    elif a.dry_run:
        say("    None found - would download Python " + (a.python or TARGET) + " with uv.")
    else:
        exe = bootstrap_uv_python(a.python or TARGET)
        say(f"    Using {exe}")

    step(2, "Creating the virtual environment")
    venv = choose_venv_dir(a.venv)
    say(f"    Location: {venv}")
    if a.dry_run:
        say("    (dry run) would create it, install requirements_common.txt, register the kernel,")
        say("    fix the notebooks' hard-coded paths, and verify.")
        return 0
    if a.recreate and venv.exists():
        shutil.rmtree(venv)
        say("    Removed the old environment.")
    vpy = venv_python(venv)
    ok = [tuple(int(x) for x in a.python.split("."))] if a.python else OK_VERSIONS
    if vpy.exists() and py_version(vpy) in ok:
        say("    Environment already exists - reusing it (use --recreate for a clean rebuild).")
    else:
        if venv.exists():
            shutil.rmtree(venv)
        venv.parent.mkdir(parents=True, exist_ok=True)
        run([exe, "-m", "venv", venv], check=True)

    step(3, "Installing packages (TensorFlow is large - this can take several minutes)")
    # an environment made by another tool (e.g. uv) may have no pip: repair it, or rebuild it
    if subprocess.run([str(vpy), "-m", "pip", "--version"], capture_output=True).returncode != 0:
        say("    This environment has no pip - repairing it.")
        if subprocess.run([str(vpy), "-m", "ensurepip", "--upgrade"], capture_output=True).returncode != 0:
            say("    Could not repair it - rebuilding the environment.")
            shutil.rmtree(venv)
            run([exe, "-m", "venv", venv], check=True)
    run([vpy, "-m", "pip", "install", "--upgrade", "pip", "wheel"], check=True)
    r = run([vpy, "-m", "pip", "install", "-r", REQ])
    if r.returncode != 0:
        say("\n  pip failed. Common causes:")
        if IS_WIN:
            say("   - Windows long paths: re-run with  --venv C:\\pv   (a very short folder)")
        say("   - No internet / proxy, or not enough disk space (needs ~5 GB).")
        return 1

    step(4, "Jupyter kernel")
    if a.no_kernel:
        say("    skipped")
    else:
        r = run([vpy, "-m", "ipykernel", "install", "--user", "--name", KERNEL_NAME, "--display-name", KERNEL_TITLE])
        say("    Registered kernel: " + KERNEL_TITLE if r.returncode == 0 else "    Could not register the kernel (non-fatal).")

    step(5, "Windows-path helper")
    say("    Installed winpaths (C:\\ paths now work inside WSL)." if install_winpaths(vpy)
        else "    Not needed on this system.")

    exit_code = 0
    step(6, "Pointing the notebooks' hard-coded paths at this folder")
    fixer = HERE / "fix_paths.py"
    if a.no_fix_paths or not fixer.exists():
        say("    skipped" if a.no_fix_paths else "    fix_paths.py not found - skipped")
    else:
        r = run([sys.executable, fixer])
        if r.returncode != 0:
            say("    fix_paths.py reported a problem (non-fatal). Run it by hand:  python fix_paths.py --dry-run")
            exit_code = exit_code or 3

    step(7, "Verifying the installation")
    if a.no_verify:
        say("    skipped")
    else:
        fails, blocked, raw = verify(vpy)
        if not fails and "DONE|0" in raw.stdout:
            say("    All packages import correctly.")
        else:
            exit_code = 2
            for _, m, kind, msg in fails:
                say(f"    FAILED: {m}  ({kind}: {msg})")
            if blocked:
                say("\n  Windows is blocking the package's native files (Smart App Control / App Control policy).")
                say("  This is a Windows security setting, not a bug in the project or in this script.")
                say("  Fixes: (a) run the notebooks inside WSL - run this script again from an Ubuntu terminal;")
                say("         (b) allow the blocked files / turn off Smart App Control (permanent), or ask your IT admin;")
                say("         (c) use another machine or Google Colab.")

    act = venv / ("Scripts/activate" if IS_WIN else "bin/activate")
    say("\n" + "=" * 70)
    say("Setup finished." if exit_code == 0 else "Setup finished WITH PROBLEMS (see above).")
    say(f"  Environment : {venv}")
    say(f"  Activate    : {'' if IS_WIN else 'source '}{act}")
    say(f"  Notebooks   : open any .ipynb in VS Code or Jupyter and pick the kernel \"{KERNEL_TITLE}\"")
    say(f"                (or run: {vpy} -m jupyter lab)")
    say("=" * 70)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
