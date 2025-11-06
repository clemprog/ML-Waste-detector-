import cv2
import numpy as np
import tensorflow as tf
import json

# Load the model and class labels
model = tf.keras.models.load_model(r'C:\Users\clemc\Downloads\System Waste System\Training\Data\trained_model\waste_classifier.h5')
with open(r'C:\Users\clemc\Downloads\System Waste System\Training\Data\trained_model\class_indices.json', 'r') as f:
    class_indices = json.load(f)
classes = {v: k for k, v in class_indices.items()}

# Prediction function
def predict_image(frame):
    img = cv2.resize(frame, (224, 224))
    img_array = np.expand_dims(img / 255.0, axis=0)
    prediction = model.predict(img_array)
    class_id = np.argmax(prediction)
    confidence = prediction[0][class_id] * 100
    label = classes[class_id]
    return f"{label.capitalize()} ({confidence:.1f}%)"

# Open webcam
cap = cv2.VideoCapture(0)

# Set HD resolution if available
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("[INFO] Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Enhance image: smooth + contrast
    frame = cv2.GaussianBlur(frame, (3, 3), 0)

    # Apply CLAHE for better contrast
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    frame = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Predict label
    label = predict_image(frame)

    # Text with black shadow for readability
    cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4)  # shadow
    cv2.putText(frame, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)  # foreground

    # Display result
    cv2.imshow("Smart Waste Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
