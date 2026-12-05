# Real-Time Touchless Palmprint Biometric Authentication System

A contactless biometric authentication system designed for real-time edge execution. The pipeline captures live video streams, tracks hand positioning via MediaPipe, normalizes mirror-drift coordinates, extracts principal valley ridges using the Modified Finite Radon Transform (MFRAT), and performs rapid cosine similarity verification over 2048-dimensional ResNet50 embeddings without requiring relational database overhead.

---

## Key Features

- **Touchless Landmark Tracking:** Uses MediaPipe Hand Tracking with mirror-drift coordinate mapping (\(x \rightarrow w - x\)) to preserve spatial alignment.
- **15-Frame Temporal Stability Filter:** Eliminates motion blur by requiring stable hand placement over consecutive frames before region-of-interest (ROI) cropping.
- **Dedicated Preprocessing Pipeline:** Sequentially chains Data Augmentation → Grayscale → CLAHE → Median Blur → Pixel Normalization → MFRAT texture extraction to isolate ridges under fluctuating ambient lighting.
- **Open-World Verification:** Decouples feature extraction (ResNet50) from authentication (Cosine Similarity), enabling zero-retraining user enrollment and profile deletion.
- **High-Speed Vectorized Matching:** Calculates matrix dot products in active memory via NumPy, completing template comparisons in ≤ 200 ms.
- **Thread-Isolated Desktop UI:** Features an asynchronous CustomTkinter dashboard maintaining a smooth 30 FPS video feed without GUI freezing.
- **Zero-Network Local Registry:** Serializes user templates to an isolated, in-memory mapped `database.pkl` file with atomic cache/disk purging.

---

## Pipeline Architecture

```
Live Camera Stream (30 FPS)
           │
           ▼
MediaPipe Landmark Tracking & Mirror Drift Correction (x → w - x)
           │
           ▼
15-Frame Temporal Stability Check → Upright 224x224 ROI Extraction
           │
           ▼
Sequential Preprocessing Engine:
[Augmentation (10x offline / 99x at live enrollment) → Grayscale → CLAHE → Median Blur → Image Normalization → MFRAT]
           │
           ▼
Feature Projection (Pre-trained ResNet50 → 2048-D Feature Vector)
           │
           ▼
Vectorized Cosine Similarity Matching Gate vs. Local Registry (database.pkl)
           │
           ▼
Asynchronous GUI Status Dispatch (CustomTkinter)
```

---

## System Requirements

- **Operating System:** Windows 10/11, macOS (Intel/Apple Silicon), or Linux (Ubuntu 20.04+)
- **Python Version:** Python 3.10 or 3.11 (3.11 recommended; TensorFlow 2.15 does not support 3.12+). The setup script downloads a suitable Python for you if none is installed.
- **Camera:** Standard USB webcam (720p or 1080p, 30 FPS capable)
- **Hardware:** Minimum 4 GB RAM, dual-core CPU with AVX2 instruction support

---

## Installation & Setup

### One-script setup (recommended)

1. Get the project folder onto your machine (clone it or unzip it) and keep the folder structure unchanged.
2. From the `ROI/environment setup` folder, run **one** command:

   | System | Command |
   |---|---|
   | Windows | double-click `environment setup/setup_environment.bat` |
   | Linux / macOS / WSL | `bash "environment setup/setup_environment.sh"` |
   | Any system | `python "environment setup/setup_environment.py"` |

3. When it finishes, open any notebook and choose the kernel **"Palm (common)"**.

The script finds (or downloads) Python 3.11, creates a virtual environment, installs every dependency, registers
the Jupyter kernel, rewrites the notebooks' hard-coded paths to match your folder, and verifies the installation.
The first run downloads about 2 GB.

> **Windows with Smart App Control:** Windows may block TensorFlow's native files
> ("An Application Control policy has blocked this file"). Run the setup from **WSL** (Ubuntu) instead.
> See **[environment setup/SETUP.md](<environment setup/SETUP.md>)** for the full guide, all options, manual installation and troubleshooting.

### Manual installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r "environment setup/requirements_common.txt"
python "environment setup/fix_paths.py"   # point the notebooks at your folder
```

---

## Dependency Manifest (`environment setup/requirements_common.txt`)

```text
numpy==1.26.4
scipy
pandas
mediapipe==0.10.21
tensorflow==2.15.1
protobuf>=4.25.3,<5
opencv-contrib-python==4.11.0.86
joblib
matplotlib
seaborn
scikit-learn
customtkinter
Pillow
jupyter
ipykernel
ipywidgets
```

---

## Project Directory Structure

```text
Palm detection/
├── ROI/                               # <- everything below lives here (run the scripts from this folder)
│   ├── 01_Augmentation.ipynb          # geometric & illumination variation generator
│   ├── 02_ROI.ipynb                   # MediaPipe landmark tracking & ROI extraction (mirror handling)
│   ├── 03_Grayscale.ipynb             # grayscale conversion
│   ├── 04_clahe.ipynb                 # CLAHE contrast enhancement
│   ├── 05_blur.ipynb                  # median-blur noise reduction
│   ├── 05_feature_mobilenet.ipynb     # MobileNet feature experiment
│   ├── 06_Normalization.ipynb         # pixel normalization
│   ├── 07_MFRAT.ipynb                 # MFRAT ridge extraction
│   ├── 07_Matching_resnet.ipynb       # matching experiments with ResNet50 features
│   ├── 08_Resnet.ipynb                # ResNet50 feature extraction (2048-D)
│   ├── 08_confusion_matrix.ipynb      # evaluation: confusion matrix
│   ├── 09_EER.ipynb                   # evaluation: equal error rate
│   ├── 09_Matching_resnet.ipynb       # authentication by cosine similarity
│   ├── 10_SVM.ipynb, 10_new_svm.ipynb # SVM classifier variants
│   ├── New_ROI.ipynb, ROI.ipynb       # ROI extraction variants
│   ├── Pipeline.ipynb                 # end-to-end pipeline
│   ├── GUI.ipynb, new_gui.ipynb       # CustomTkinter interface prototypes
│   ├── Realtime.ipynb                 # real-time webcam application (final)
│   ├── realtime_app.py                # the same application as a runnable script
│   ├── Database/
│   │   └── database.pkl               # enrolled user templates (embeddings, labels, handedness, file paths)
│   ├── MFRT image new/                # MFRAT output images (reference gallery)
│   ├── 01_..04_* folders              # intermediate images produced by each preprocessing step
│   │
│   ├── environment setup/             # everything needed to set up the environment on a new machine
│   │   ├── setup_environment.py/.bat/.sh  # one-click setup (see SETUP.md)
│   │   ├── requirements_common.txt    # packages for all notebooks
│   │   ├── fix_paths.py               # points hard-coded paths at your folder
│   │   ├── winpaths.py                # lets C:\ paths work inside WSL
│   │   └── SETUP.md                   # setup guide
│   ├── camera_stream_server.py        # optional: stream a Windows webcam into WSL
│   ├── README.md                      # project documentation (this file)
│   └── LICENSE.txt
├── Preprocessing/                     # earlier copies of the preprocessing notebooks
├── Research paper/                    # research-paper copy of the augmentation notebook
└── hand_landmarker (1).task           # MediaPipe hand landmark model file
```

---

## Running the Application

Launch the main interface in one of two ways (after [setup](<environment setup/SETUP.md>)):

- **As a notebook:** open `Realtime.ipynb`, choose the kernel **"Palm (common)"**, and run all cells.
- **As a script:** activate the environment, then run
  ```bash
  python realtime_app.py
  ```

The application reads the enrolled templates from `Database/database.pkl`.

### Operating Instructions:

1. **Enrollment (New User):**
   - Type the user's name/ID into the **Target User ID** box in the left panel.
   - Place the palm in front of the camera until the tracking square appears around it.
   - Click **AUTO-CAPTURE & ENROLL USER**. The app captures the *current* frame immediately, detects whether it is a left or right hand, and creates **99 augmented variations** (brightness and small rotations) of it.
   - Each image goes through Grayscale → CLAHE → Median Blur → Normalization → MFRAT → ResNet50 (2048-D vector). The vectors are appended to `Database/database.pkl`, and the MFRAT images are saved in `01_Symmetric_Palm_ROI_Enrolled/<user>/<hand>/`.

2. **Real-Time Verification (automatic):**
   - Present your palm to the camera. The tracking square changes colour while the hand is held steady.
   - Once the hand has been tracked for **15 frames** (the counter drops back if the hand leaves the view), the app automatically extracts the live ROI and compares it by cosine similarity with the stored profiles for the same hand.
   - The status label shows **VERIFIED: [User ID]** or **ACCESS REJECTED**, and the result panel shows the live MFRAT patch, the closest reference image, and the top-5 similarity scores (accept threshold: 0.85).
   - A short cooldown follows each decision to avoid repeated triggers.

3. **User Management:**
   - To delete a profile, type its ID in the **Target User ID** box and click **REMOVE USER FROM DATABASE**, then confirm. All of that user's vectors are removed from memory and from `database.pkl` at once.

---

## Mathematical Formulation

- **Coordinate Inversion (Mirror Drift Correction):**
  $$x' = w - x$$
  *(where $w$ is the frame width, e.g., 640 px)*

- **Cosine Similarity Verification Gate:**
  $$\text{Similarity}(A, B) = \frac{A \cdot B}{\Vert{}A\Vert{} \Vert{}B\Vert{}} = \frac{\sum_{i=1}^{2048} A_i B_i}{\sqrt{\sum_{i=1}^{2048} A_i^2} \sqrt{\sum_{i=1}^{2048} B_i^2}}$$

- **Matching Rule:**
  $$\text{Decision} = \begin{cases} \text{Grant Access}, & \max(\text{Similarity}) \ge \tau \\ \text{Deny Access}, & \max(\text{Similarity}) < \tau \end{cases}$$
  *(where $\tau$ is the configurable verification threshold, default: `0.85`)*

---

## Troubleshooting

- **Setup problems** (Windows "Application Control" block, long-path errors, `FileNotFoundError` on `C:\Users\...` paths, missing kernel): see the troubleshooting table in **[environment setup/SETUP.md](<environment setup/SETUP.md>)**.
- **Webcam Access Denied:** Ensure the terminal/IDE has permission to access system camera devices.
- **Low FPS / Frame Drop:** Ensure OpenCV is using default hardware acceleration. Check that background inferences are running asynchronously without blocking the main CustomTkinter GUI loop.
- **Corrupted Registry:** If `database.pkl` becomes unreadable, back it up and delete it; the application will automatically reinitialize an empty template dictionary on the next start.