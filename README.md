# 🧠 Real-Time AI Emotion Analytics System

A real-time facial emotion recognition dashboard built with **Streamlit**, **OpenCV**, and **DeepFace**. It captures live webcam video, detects faces, classifies facial expressions across 7 emotions, and presents the dominant emotion and confidence score on an interactive dashboard.

This project is designed for educational and research use and demonstrates how AI can interpret human sentiment from visual cues in applications such as human-computer interaction, learning analytics, and user experience research.

## 📊 Data Source

This project does not rely on a custom offline dataset stored in the repository. Instead, it uses:

- Real-time webcam video input as the live data source
- Pretrained DeepFace facial emotion models for inference
- No manual dataset upload required during normal usage

## ✨ Features

- Real-time webcam emotion detection
- Live video stream with smooth, non-flickering face bounding box overlay
- Dominant emotion classification across seven categories
- Live confidence card for the detected emotion
- Graceful face-detection status and automatic webcam cleanup on stop
- Lightweight and easy to run locally

### Supported Emotions

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## 🧩 Tech Stack

| Component | Technology |
| --- | --- |
| UI | Streamlit |
| Computer Vision | OpenCV |
| AI / Emotion Recognition | DeepFace + TensorFlow (`tf-keras`) |
| Visualization | Streamlit HTML/CSS emotion card |

## 🏗️ Project Structure

```text
AI-Emotion-Analytics-System/
├── app.py            # Main Streamlit application
├── requirements.txt  # Python dependencies
├── README.md         # Project documentation
└── LICENSE           # MIT License
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nibin12343/AI-Emotion-Analytics-System.git
cd AI-Emotion-Analytics-System
```

### 2. Create a virtual environment (recommended)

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

Open the local URL shown in the terminal (typically `http://localhost:8501`), then check **▶ Start Camera** in the sidebar.

## ⚙️ Model Configuration

If `DEEPFACE_HOME` is not already set in your environment, `app.py` defaults to `D:\deepface_models` when the `D:` drive is available on Windows, and otherwise falls back to a local `deepface_models` folder next to `app.py`.

You can override this at any time by setting the `DEEPFACE_HOME` environment variable before starting the app:

```powershell
$env:DEEPFACE_HOME = "D:\my_models"
streamlit run app.py
```

## 🧠 How It Works

1. The webcam captures live frames using OpenCV.
2. Every 3rd frame is analyzed by `DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False, silent=True)` to balance responsiveness and accuracy.
3. The app verifies that a valid face region was detected, extracts emotion probabilities, and identifies the dominant emotion.
4. The UI updates the live confidence card and draws the cached face bounding box smoothly on every frame.
5. When stopped, a `try ... finally` block ensures the webcam is cleanly released.

## 🛠️ Troubleshooting

### Webcam not opening

- Make sure your webcam is connected and not already in use by another app.
- Grant camera permissions to your terminal/browser and restart the app.

### DeepFace model download issues

- Ensure you have a stable internet connection for the first model download.
- Verify that your `DEEPFACE_HOME` path is writable.

### Dependency errors

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## ⚠️ Disclaimer

This project is intended for educational, research, and demonstration purposes only. It is not meant for surveillance, profiling, or decision-making systems without explicit consent and proper ethical review.

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

- [DeepFace](https://github.com/serengil/deepface)
- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)
- TensorFlow community
