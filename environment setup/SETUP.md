# Setup Guide

This guide gets the project running on a new machine with **one script**. For what the project does,
see the project [README.md](../README.md).

---

## Quick start

1. **Get the project folder** onto your machine (clone it or unzip it). Keep the folder structure as it is:
   the `ROI` folder (notebooks) sits inside the `Palm detection` folder, and this `environment setup` folder sits inside `ROI`.
2. **Run the setup script** from this `environment setup` folder (`ROI/environment setup`):

   | System | Command |
   |---|---|
   | Windows | double-click `setup_environment.bat` (or run it from a terminal) |
   | Linux / macOS / WSL | `bash setup_environment.sh` |
   | Any system | `python setup_environment.py` |

3. **Wait.** The first run downloads about 2 GB (TensorFlow is large) and takes several minutes.
4. **Open a notebook** in VS Code or Jupyter and choose the kernel **"Palm (common)"**.

That is all. The script ends with a summary telling you where the environment is and how to activate it.

You need **any Python 3.8 or newer** to start the script. If Python 3.10 or 3.11 is not installed, the script
downloads Python 3.11 for you (no administrator rights needed). It needs an internet connection and about 5 GB of
free disk space.

---

## What the script does

| Step | Action |
|---|---|
| 1 | Finds Python **3.10 or 3.11** (3.11 preferred). If missing, downloads Python 3.11 with `uv`. |
| 2 | Creates a virtual environment: `ROI/.venv` by default. On Windows, if that path is too long and Windows long paths are off, it uses `~\venvs\palm_common` instead. |
| 3 | Installs everything in `requirements_common.txt`. |
| 4 | Registers a Jupyter kernel named **"Palm (common)"**. |
| 5 | On **WSL only**: installs `winpaths.py`, so notebooks written with `C:\...` paths work unchanged. |
| 6 | Runs `fix_paths.py`, which rewrites the notebooks' hard-coded paths to point at where **you** put the project. |
| 7 | Checks that every package imports, and tells you what to do if something is blocked. |

The script is safe to run again. It reuses an existing environment and repairs it if needed.

### Options

```text
python setup_environment.py --help

--venv PATH       where to create the environment (default: ROI/.venv)
--python 3.11     force a Python version (3.10 or 3.11)
--recreate        delete the environment first and rebuild it from scratch
--no-kernel       do not register the Jupyter kernel
--no-fix-paths    do not rewrite paths in the notebooks
--no-verify       skip the final import check
--dry-run         show the plan and change nothing
```

---

## What gets installed

Listed in `requirements_common.txt` (Python 3.11):

| Package | Used for |
|---|---|
| `tensorflow==2.15.1` | ResNet50 feature extraction |
| `mediapipe==0.10.21` | hand landmark tracking |
| `opencv-contrib-python==4.11.0.86` | image processing, camera |
| `numpy==1.26.4`, `scipy`, `pandas` | numerics and data |
| `scikit-learn`, `seaborn`, `matplotlib` | SVM, evaluation, plots |
| `customtkinter`, `Pillow` | desktop interface |
| `joblib` | saving and loading the template database |
| `jupyter`, `ipykernel`, `ipywidgets` | running the notebooks |

Some entries are pinned because the pinned versions work together (for example, `numpy` below 2 and
`protobuf` 4.x are needed by TensorFlow 2.15 and MediaPipe 0.10.21).

---

## Fixing hard-coded paths (`fix_paths.py`)

The notebooks were written on the author's PC and contain absolute paths such as
`C:\Users\...\Palm detection\ROI\Data 2`. The setup script runs `fix_paths.py` to point these at your folder.
You can also run it yourself:

```bash
python fix_paths.py             # fix all notebooks and .py files in the project
python fix_paths.py --dry-run   # only show what would change
python fix_paths.py --restore   # undo the last run from its backup
```

- Backups are saved in `path_fix_backups/<timestamp>/` before anything is changed.
- Paths are written with forward slashes (`C:/Users/you/...`), which work on Windows, Linux, macOS and WSL.
- Paths that do **not** contain the folder name `Palm detection` (for example, sample images from the
  author's Desktop) are listed but **not** changed. Edit those by hand or point them at your own images.

---

## Running the notebooks

1. Open the `ROI` folder (one level up) in VS Code (or run `<environment>/bin/python -m jupyter lab`).
2. Open a notebook, click **Select Kernel**, and choose **"Palm (common)"**.
3. Run the notebooks in numeric order: `01_Augmentation` to `10_...`. Earlier steps produce files that later steps read.

> **Some notebooks fail with "file not found" on a fresh copy.** They read files produced by earlier steps
> (for example `05_palm_embeddings latest work.pkl`, `05_resnet_features.npy`, `palm_svm_model.pkl`).
> Those files are not part of the project folder. Run the earlier notebooks to regenerate them.

### Running the real-time application

`realtime_app.py` is the real-time application as a script. After setup, on Windows, Linux or macOS with a
webcam:

```bash
# activate the environment first (the setup summary prints the exact command), then:
python realtime_app.py
```

It expects `Database/database.pkl` (the enrolled template database) next to it.

---

## Windows: "An Application Control policy has blocked this file"

On some Windows 11 PCs, **Smart App Control** blocks unsigned native files. TensorFlow's, OpenCV's and
MediaPipe's compiled files can be among them. The script reports the problem in step 7. Windows itself
refuses to run those files; it is not a bug in this project.

Your options:

1. **Use WSL (recommended).** Install WSL and Ubuntu, open an Ubuntu terminal, go to the project folder
   (`cd "/mnt/c/.../Palm detection/ROI/environment setup"`) and run `bash setup_environment.sh`. Programs run inside WSL are not
   blocked. Create the project's working folders in the Linux home directory (`~/projects/...`) for speed.
2. Ask your IT administrator to allow the blocked files.
3. Turn Smart App Control off (Windows Security > App & browser control > Smart App Control). **This cannot be
   undone** without reinstalling Windows.
4. Use another machine, or Google Colab for the notebooks.

### Webcam inside WSL

WSL cannot see the webcam by default, and forwarding it with `usbipd` did not work reliably with the camera tested
(frames arrived empty). The approach that worked was to capture the camera on Windows and stream it into WSL
with `camera_stream_server.py`, then point the app at the stream with the `CAMERA_URL` environment variable.
`start_palm_app.bat` / `start_palm_app.ps1` automate this, but they are written for the author's machine
(they assume a WSL copy of the app at `~/projects/palm_realtime`). Adapt the paths before using them.

---

## Manual installation (if you prefer not to use the script)

```bash
# 1. Python 3.10 or 3.11 is required (TensorFlow 2.15 does not support 3.12+)
python3.11 -m venv .venv

# 2. Activate
source .venv/bin/activate          # Linux / macOS / WSL
.venv\Scripts\activate             # Windows

# 3. Install
python -m pip install --upgrade pip
python -m pip install -r requirements_common.txt

# 4. Jupyter kernel (optional)
python -m ipykernel install --user --name palm-common --display-name "Palm (common)"

# 5. Point the notebooks at your folder
python fix_paths.py
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `pip` fails with "No such file or directory" on a very long path (Windows) | Rerun with a short folder: `python setup_environment.py --venv C:\pv` |
| `No matching distribution found for tensorflow==2.15.1` | Your Python is 3.12 or newer. Use 3.10 or 3.11 (`--python 3.11`). |
| Setup stops at step 1 with a download error | Check your internet connection or proxy, or install Python 3.11 from python.org and rerun. |
| Notebook says `FileNotFoundError` for a `C:\Users\...` path | Run `python fix_paths.py`. If the path has no "Palm detection" in it, edit it by hand. |
| Kernel "Palm (common)" is not listed | Rerun the script without `--no-kernel`, then restart VS Code or Jupyter. |
| Something is broken and you want a clean start | `python setup_environment.py --recreate` |
| Undo the path rewrite | `python fix_paths.py --restore` |

---

## Files added by the setup tooling

The first four live in `ROI/environment setup/`; the rest stay in `ROI/`.

| File | Purpose |
|---|---|
| `setup_environment.py` / `.bat` / `.sh` | the one-click setup |
| `requirements_common.txt` | package list for all notebooks |
| `fix_paths.py` | rewrites hard-coded paths to your folder |
| `winpaths.py` | lets `C:\...` paths work inside WSL (installed automatically on WSL) |
| `../realtime_app.py` | the real-time application as a script (in `ROI`) |
| `../camera_stream_server.py`, `../start_palm_app.*` | WSL camera streaming (author's setup, in `ROI`) |
