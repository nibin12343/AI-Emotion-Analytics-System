# Real-Time AI Emotion Analytics System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A real-time facial emotion recognition dashboard built with **Streamlit**, **OpenCV**, and **DeepFace**. It captures live webcam video, detects faces, classifies facial expressions across 7 emotions, and displays the dominant emotion, confidence score, and cached bounding box on an interactive dashboard.

## Preview

![Live Webcam Emotion Detection Output](docs/emotion_detection_output.png)

## Features

- Real-time webcam video capture via OpenCV with automatic camera cleanup on stop
- Dominant emotion classification across **7 categories**: `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`
- Inference every **3rd frame** with cached bounding-box overlays to prevent flicker and keep the Streamlit UI responsive
- Live confidence card and face-detection status feedback
- Runs locally with pretrained DeepFace models (no custom offline dataset required)

## Tech Stack

| Component | Technology |
| --- | --- |
| UI & Dashboard | Streamlit |
| Computer Vision | OpenCV |
| Emotion Classification | DeepFace + TensorFlow (`tf-keras`) |

## Project Structure

```text
AI-Emotion-Analytics-System/
├── app.py                              # Main Streamlit application
├── docs/
│   └── emotion_detection_output.png    # Live dashboard preview
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
└── LICENSE                             # MIT License
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nibin12343/AI-Emotion-Analytics-System.git
cd AI-Emotion-Analytics-System
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

On Windows:

```powershell
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (typically `http://localhost:8501`) and check **Start Camera** in the sidebar.

## Model Directory Configuration

If `DEEPFACE_HOME` is unset, `app.py` defaults to `D:\deepface_models` when the `D:` drive exists on Windows, and falls back to a local `deepface_models` directory next to `app.py`. Override it before running if needed:

```powershell
$env:DEEPFACE_HOME = "D:\my_models"
streamlit run app.py
```

## How It Works

1. OpenCV reads live frames from the default webcam (`cv2.VideoCapture(0)`).
2. Every 3rd frame is passed to `DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)` to balance responsiveness and accuracy.
3. Validated face regions update the live confidence card and cached bounding-box overlay drawn smoothly across frames.
4. A `try ... finally` block releases the webcam cleanly when stopped.

## Troubleshooting

- **Webcam not opening:** Confirm no other app is holding the camera and OS camera permissions are enabled.
- **Model download issues:** Ensure an active internet connection on the first run and write access to `DEEPFACE_HOME`.
- **Dependency issues:** Run `python -m pip install --upgrade pip && pip install -r requirements.txt`.

## Disclaimer

Intended for educational, research, and demonstration purposes only — not for surveillance, profiling, or automated decision-making without explicit consent.

## License

Licensed under the [MIT License](LICENSE).

## Acknowledgements

- [DeepFace](https://github.com/serengil/deepface)
- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)
- TensorFlow community
