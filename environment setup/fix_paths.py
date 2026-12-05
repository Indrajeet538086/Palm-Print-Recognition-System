#!/usr/bin/env python3
"""Make the notebooks portable: point every hard-coded project path at WHERE THE PROJECT IS NOW.

The notebooks contain absolute paths from the author's PC, e.g.
    r"C:\\Users\\singh\\Users\\singh\\Desktop\\Palm detection\\ROI\\Data 2"
Run this once after copying the project to a new machine / folder:

    python fix_paths.py             # fix all notebooks (*.ipynb) and *.py in the project
    python fix_paths.py --dry-run   # only show what would change
    python fix_paths.py --restore   # undo: put back the originals from the newest backup
    python fix_paths.py --root PATH # treat PATH as the project folder instead of auto-detecting it

How it works
  * The project folder is the one that contains the ROI folder (the "Palm detection" folder); this script lives
    in ROI/environment setup.
  * Every string literal that contains the marker folder name "Palm detection" is rewritten so that the part
    up to and including "Palm detection" becomes your real project folder. Written with forward slashes, which
    work on Windows, Linux, macOS and WSL (and inside the winpaths helper).
  * Safe to run repeatedly. Originals are saved to  <project>/path_fix_backups/<timestamp>/ first.
  * Absolute paths that do NOT contain the marker (e.g. C:\\Users\\other\\...) are listed so you can fix
    them by hand; the script never guesses those.
Standard library only.
"""
import argparse
import ast
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

MARKER = "Palm detection"
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".ipynb_checkpoints",
             "path_fix_backups", "notebook_backups_before_path_fix"}
SKIP_FILES = {"fix_paths.py", "winpaths.py", "setup_environment.py", "camera_stream_server.py"}
HERE = Path(__file__).resolve().parent


def find_project():
    """The project folder is the nearest parent that contains the ROI folder (this script lives in ROI/environment setup)."""
    for p in [HERE, *HERE.parents]:
        if (p / "ROI").is_dir():
            return p
    return HERE.parent.parent

# string literal (not f-strings) whose body contains the marker
LIT = re.compile(
    r"""(?P<prefix>(?<![A-Za-z0-9_])[rRuU]?)(?P<q>["'])(?P<body>[^"'\n]*?""" + re.escape(MARKER) + r"""[^"'\n]*?)(?P=q)""")
# any absolute-looking path literal (Windows drive or /home|/Users|/mnt), for the "not fixed" report
ABS = re.compile(r"""(?P<prefix>(?<![A-Za-z0-9_])[rRuU]?)(?P<q>["'])(?P<body>(?:[A-Za-z]:[\\/]|/mnt/[a-z]/|/home/|/Users/)[^"'\n]*)(?P=q)""")
ROOT_LINE = re.compile(r"""^(?P<ind>\s*)(?P<name>_WIN_ROOT|_WSL_ROOT)\s*=\s*.*$""", re.M)


def to_wsl(p: str) -> str:
    """C:/x/y -> /mnt/c/x/y"""
    return "/mnt/" + p[0].lower() + "/" + p[3:] if len(p) > 2 and p[1] == ":" else p


def rewrite(src, root_fwd, report_unfixed):
    """Return (new_source, number_of_literals_changed)."""
    changed = 0

    def sub(m):
        nonlocal changed
        raw = "r" in m.group("prefix").lower()
        body = m.group("body")
        text = body if raw else body.replace("\\\\", "\\")
        # f-strings are excluded by the lookbehind on prefix; skip literals with format braces to be safe
        if "{" in text or "}" in text:
            return m.group(0)
        i = text.index(MARKER) + len(MARKER)
        # the segment before MARKER must be a path separator (or start) - otherwise it is just text
        before = text[:text.index(MARKER)]
        if before and before[-1] not in "\\/":
            return m.group(0)
        rest = text[i:].replace("\\", "/")
        new_body = root_fwd + rest
        new_lit = f'{m.group("q")}{new_body}{m.group("q")}'
        if new_lit == m.group(0):      # already correct (makes the script idempotent)
            return m.group(0)
        changed += 1
        return new_lit

    new = LIT.sub(sub, src)

    # helper constants written earlier by the project (resolve_image_path): make them explicit and OS-correct
    def roots(m):
        nonlocal changed
        val = to_wsl(root_fwd) if m.group("name") == "_WSL_ROOT" and os.name == "nt" else root_fwd
        line = f'{m.group("ind")}{m.group("name")} = "{val}/ROI"'
        if line != m.group(0):
            changed += 1
        return line
    if "_WIN_ROOT" in new or "_WSL_ROOT" in new:
        new = ROOT_LINE.sub(roots, new)

    if new == src:                 # net effect nil (e.g. helper constants rewritten to the same text)
        changed = 0

    for m in ABS.finditer(new):
        b = m.group("body").replace("\\", "/")
        if b.startswith(root_fwd) or b.startswith(to_wsl(root_fwd)):
            continue
        report_unfixed.append(m.group("body"))
    return new, changed


def py_ok(src):
    try:
        ast.parse("\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))))
        return True
    except SyntaxError:
        return False


def process_notebook(path, root_fwd, apply, unfixed):
    raw = path.read_text(encoding="utf8")
    nb = json.loads(raw)
    total = 0
    for c in nb["cells"]:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c["source"])
        new, n = rewrite(src, root_fwd, unfixed)
        if n:
            if py_ok(src) and not py_ok(new):
                raise SystemExit(f"Refusing to write {path}: the rewrite would break a cell's syntax.")
            c["source"] = new.splitlines(keepends=True)
            total += n
    if total and apply:
        indent = 2 if raw.startswith('{\n  "') else 1
        path.write_text(json.dumps(nb, indent=indent, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""),
                        encoding="utf8", newline="\n")
    return total


def process_py(path, root_fwd, apply, unfixed):
    src = path.read_text(encoding="utf8")
    new, n = rewrite(src, root_fwd, unfixed)
    if n:
        if py_ok(src) and not py_ok(new):
            raise SystemExit(f"Refusing to write {path}: the rewrite would break its syntax.")
        if apply:
            path.write_text(new, encoding="utf8", newline="\n")
    return n


def files_under(project):
    for dirpath, dirnames, filenames in os.walk(project):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            if f.endswith((".ipynb", ".py")) and f not in SKIP_FILES:
                yield Path(dirpath) / f


def main():
    ap = argparse.ArgumentParser(description="Point hard-coded project paths at this machine's project folder.")
    ap.add_argument("--root", help='project folder ("Palm detection"); default: parent of this script\'s folder')
    ap.add_argument("--dry-run", action="store_true", help="show changes without writing anything")
    ap.add_argument("--restore", action="store_true", help="restore files from the newest backup")
    a = ap.parse_args()

    project = Path(a.root).expanduser().resolve() if a.root else find_project()
    backups = project / "path_fix_backups"

    if a.restore:
        if not backups.exists() or not any(backups.iterdir()):
            raise SystemExit("No backups found.")
        newest = sorted(p for p in backups.iterdir() if p.is_dir())[-1]
        n = 0
        for f in newest.rglob("*"):
            if f.is_file():
                dest = project / f.relative_to(newest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
                n += 1
        print(f"Restored {n} file(s) from {newest}")
        return 0

    root_fwd = str(project).replace("\\", "/")
    print(f"Project folder : {project}")
    print(f"Paths will use : {root_fwd}/...")
    print(("DRY RUN - nothing will be written\n") if a.dry_run else "")

    stamp = backups / time.strftime("%Y%m%d_%H%M%S")
    changed, unfixed_all = {}, {}
    for f in sorted(files_under(project)):
        unfixed = []
        try:
            n = (process_notebook if f.suffix == ".ipynb" else process_py)(f, root_fwd, False, unfixed)
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
            print(f"  skipped {f.name}: {type(e).__name__}")
            continue
        if n:
            changed[f] = n
        if unfixed:
            unfixed_all[f] = sorted(set(unfixed))

    if not a.dry_run:
        for f in changed:
            rel = f.relative_to(project)
            dest = stamp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
        for f in changed:
            (process_notebook if f.suffix == ".ipynb" else process_py)(f, root_fwd, True, [])

    verb = "would change" if a.dry_run else "changed"
    print(f"{verb} {sum(changed.values())} path(s) in {len(changed)} file(s):")
    for f, n in changed.items():
        print(f"  {n:3d}  {f.relative_to(project)}")
    if changed and not a.dry_run:
        print(f"\nBackups: {stamp}   (undo with: python fix_paths.py --restore)")
    if not changed:
        print("  (everything already points at this folder)")
    if unfixed_all:
        print("\nAbsolute paths NOT fixed (no 'Palm detection' in them - check by hand):")
        for f, ps in unfixed_all.items():
            for p in ps[:5]:
                print(f"  {f.relative_to(project)}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
