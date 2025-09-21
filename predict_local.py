import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Path to image
# IMAGE_PATH = "/sample1.jpg"
IMAGE_PATH = r"C:\Codings\Personal Open AI\OpenCV\Age_Gender\Age_Model\sample3.jpg"

# Load the trained model
model = load_model("final_age_regression_model.keras")

# Constants
IMG_SIZE = (224, 224)

# Load the image
image = cv2.imread(IMAGE_PATH)
if image is None:
    print("Error: Could not load image.")
    exit()

# Create a copy for display
output_image = image.copy()

# Convert to grayscale for face detection
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Load OpenCV's Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Detect faces
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

# Loop through detected faces
for (x, y, w, h) in faces:
    face = image[y:y+h, x:x+w]

    try:
        # Preprocess the face
        face_resized = cv2.resize(face, IMG_SIZE)
        face_normalized = face_resized / 255.0
        face_input = np.expand_dims(face_normalized, axis=0)

        # Predict age
        predicted_age = model.predict(face_input)[0][0]
        # predicted_age = round(predicted_age, 1)
        predicted_age = int(round(predicted_age))
        # Draw rectangle and text
        label = f"Age: {predicted_age}"
        cv2.rectangle(output_image, (x, y), (x+w, y+h), (0, 255, 0), 1)
        cv2.putText(output_image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    except Exception as e:
        print(f"Error processing a face: {e}")

# Show the result
cv2.imshow("Predicted Ages - Press any key to close", output_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
