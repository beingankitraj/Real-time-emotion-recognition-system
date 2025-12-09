import cv2
import os

class FaceDetector:
    def __init__(self, cascade_path=None):
        if cascade_path is None:
            # Use the default haarcascade provided by opencv-python
            self.cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        else:
            self.cascade_path = cascade_path
            
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
        if self.face_cascade.empty():
            print(f"Error: Could not load face cascade from {self.cascade_path}")

    def detect_faces(self, gray_frame, scale_factor=1.1, min_neighbors=5, min_size=(30, 30)):
        """
        Detects faces in a grayscale image.
        Returns a list of (x, y, w, h) tuples.
        """
        faces = self.face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size
        )
        return faces
