# Glow Beauty Studio – Virtual Makeup Editor

Glow Beauty Studio is a Python-based virtual makeup application that allows users to apply different makeup effects to their face using a webcam or an uploaded photograph.

The application uses **Tkinter** for its desktop user interface, **OpenCV** for image processing, and **MediaPipe Face Mesh** for facial landmark detection.

## Features

- **Webcam Makeup:** Apply makeup effects to a live webcam feed.
- **Photo Makeup:** Upload a photograph and apply makeup effects.
- **Foundation:** Apply foundation with adjustable intensity.
- **Concealer:** Apply concealer to selected facial areas.
- **Contour and Highlight:** Enhance facial features.
- **Eyeshadow:** Apply eyeshadow shades around the eyelids.
- **Eyeliner:** Add eyeliner effects.
- **Eyelashes:** Apply different eyelash styles.
- **Eyebrows:** Enhance eyebrow appearance.
- **Blush:** Apply blush to the cheeks.
- **Lipstick:** Apply different lipstick shades.
- **Before and After Preview:** Compare the original and edited appearance.
- **Save Edited Images:** Save your makeup results.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Tkinter | Desktop graphical user interface |
| OpenCV | Image and webcam processing |
| MediaPipe Face Mesh | Facial landmark detection |
| NumPy | Image and numerical operations |
| Pillow (PIL) | Image display and handling |

## Project Structure

```text
Glow-Beauty-Studio/
│
├── main.py
├── face_detection.py
├── makeup.py
├── makeup_utils.py
│
├── face_test.py
├── makeup_test.py
├── webcam_test.py
│
├── input_images/
├── output_images/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```powershell
git clone https://github.com/avyaktha22/Glow-Beauty-Studio.git
cd Glow-Beauty-Studio
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### 5. Install dependencies

```powershell
pip install -r requirements.txt
```

## Run the Application

Run the following command from the project directory:

```powershell
python main.py
```

The Glow Beauty Studio desktop application will open.

## How to Use

1. Launch the application.
2. Open the Makeup Studio.
3. Choose webcam mode or upload a photograph.
4. Select the makeup effects you want to apply.
5. Adjust the makeup shades and intensity using the available controls.
6. Preview the edited result.
7. Save the final image.

## How It Works

1. The user selects a photograph or starts the webcam.
2. MediaPipe Face Mesh detects facial landmarks.
3. OpenCV processes the image using the detected facial regions.
4. Makeup effects are applied using facial masks, colour blending and image-processing techniques.
5. The processed image is displayed in the application.
6. The user can save the edited result.

## Requirements

- Windows 10 or Windows 11
- Python 3.12 (64-bit recommended)
- Webcam (for live makeup mode)

Install the required packages using:

```powershell
pip install -r requirements.txt
```

## Future Enhancements

- Virtual dress try-on for Western and Traditional outfits.
- Jewellery recommendations based on outfit colour and style.
- AI-powered outfit and makeup suggestions.
- More realistic makeup blending.
- Additional makeup styles and customization options.

## Author

Developed as a Python-based Virtual Makeup Editor project.
