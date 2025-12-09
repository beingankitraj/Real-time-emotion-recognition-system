# Real-Time Emotion Recognition System

## Overview
This system detects faces in real-time from a webcam feed, predicts 7 basic emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral), and logs the data to a dashboard.

## Setup
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Weights**:
   - The system expects a trained model at `models/emotion_model.h5`.
   - **Note**: Since this is a fresh install, `app.py` will run with initialized (random) weights if no file is found. You need to train the model on the FER-2013 dataset or download a pre-trained `mini_XCEPTION` model and save it as `models/emotion_model.h5`.

## Running the Application
1. **Start the Emotion Recognition (Webcam)**:
   ```bash
   cd src
   python app.py
   ```
   Press `q` to quit the video window.

2. **Start the Dashboard**:
   Open a new terminal:
   ```bash
   cd src
   streamlit run dashboard.py
   ```
   The dashboard will open in your browser (usually http://localhost:8501).

## Structure
- `src/model.py`: CNN Architecture.
- `src/app.py`: Main video processing loop.
- `src/dashboard.py`: Streamlit visualization.
- `data/emotions.csv`: Log file (auto-generated).
