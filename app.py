import cv2
import numpy as np
import datetime
import os
import pandas as pd
from model import build_model
from detect import FaceDetector
from tensorflow.keras.preprocessing.image import img_to_array

# --- Configuration ---
width, height = 48, 48
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
log_file = '../data/emotions.csv'
model_path = '../models/emotion_model.h5'

# Initialize CSV if not exists
if not os.path.exists(log_file):
    df = pd.DataFrame(columns=['Timestamp', 'Emotion'])
    df.to_csv(log_file, index=False)

def log_emotion(emotion):
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    # Append to CSV efficiently? For MVP, just append mode
    # In production, use a database or batch write.
    with open(log_file, 'a') as f:
        f.write(f"{timestamp},{emotion}\n")

def preprocess_face(face_img):
    # Resize to 48x48
    face_img = cv2.resize(face_img, (width, height))
    face_img = face_img.astype("float") / 255.0
    face_img = img_to_array(face_img)
    face_img = np.expand_dims(face_img, axis=0)
    return face_img

def main():
    # 1. Load Model
    model = build_model(num_classes=len(emotion_labels))
    try:
        if os.path.exists(model_path):
            model.load_weights(model_path)
            print("Model weights loaded successfully.")
        else:
            print("[WARNING] No model weights found at", model_path)
            print("[WARNING] Predictions will be random/untrained.")
    except Exception as e:
        print(f"Error loading weights: {e}")

    # 2. Initialize Camera and Detector
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting Video Stream... Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detect_faces(gray)

        for (x, y, w, h) in faces:
            # ROI for the face
            face_roi = gray[y:y+h, x:x+w]
            
            try:
                processed_face = preprocess_face(face_roi)
                preds = model.predict(processed_face, verbose=0)[0]
                label_idx = np.argmax(preds)
                emotion = emotion_labels[label_idx]
                probability = preds[label_idx]

                # Draw bounding box and label
                color = (0, 255, 0) # Green
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                text = f"{emotion}: {probability:.2f}"
                cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Log data (maybe throttle this to not write every frame? e.g. every 1 sec)
                # For MVP, we stick to writing every frame or every N frames to avoid IO bottleneck
                if np.random.rand() < 0.1: # simple sampling 10% of frames to reduce I/O
                     log_emotion(emotion)

            except Exception as e:
                print(f"Prediction Error: {e}")

        cv2.imshow('Real-Time Emotion Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
