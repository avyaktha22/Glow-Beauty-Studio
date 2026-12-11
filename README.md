# YouCam-style Makeup Editor — Day 1 MVP

This is a local Python web app built with Streamlit, OpenCV, MediaPipe Face Mesh and NumPy.
The first feature is lipstick application with selectable shades, finishes and intensity.

## Recommended setup
- Windows 10/11
- Python 3.11 (64-bit)
- VS Code

## 1. Create and activate a virtual environment

Open a terminal in this project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. Install packages

```powershell
pip install -r requirements.txt
```

No separate face-landmark model download is required for this version: the legacy
MediaPipe Face Mesh API ships its model assets in the installed package.

## 3. Run the app

```powershell
streamlit run app.py
```

A browser tab should open. If it does not, open the local URL printed in the terminal
(usually http://localhost:8501).

## 4. Use it
1. Upload a clear, front-facing JPG/PNG/WEBP face photo.
2. Select a lipstick shade.
3. Choose Sheer / Matte / Gloss / Satin.
4. Adjust intensity.
5. Download the PNG result.

## Troubleshooting

### `No matching distribution found for mediapipe`
Use 64-bit Python 3.11, then recreate the environment and install requirements.
Check with `python --version` and `python -c "import struct; print(struct.calcsize('P')*8)"`.

### `No face detected`
Use a well-lit, front-facing photo. The mouth should not be covered, cropped, or blurred.

### App command not found
Make sure `.venv` is activated, then run:
`python -m streamlit run app.py`

## Scope
This is a one-day prototype, not a production-grade YouCam clone. It implements lipstick only.
The next features can be added one at a time: blush, eyeshadow, eyeliner, eyebrow tint,
then webcam mode and UI polish.
