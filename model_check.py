import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from collections import Counter

# Load your trained model
model = load_model('desk_model.keras')

# Define class labels
class_labels = ['Focused', 'Distracted', 'Sleeping']

# Start webcam
cap = cv2.VideoCapture(0)

# Accuracy tracking
predictions_log = []
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    resized = cv2.resize(frame, (224, 224))
    img_array = img_to_array(resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)
    print("Raw prediction:", prediction)
    predicted_index = np.argmax(prediction)
    label = class_labels[predicted_index]
    confidence = prediction[0][predicted_index]

    # Log prediction
    predictions_log.append(predicted_index)
    frame_count += 1

    # Calculate running accuracy (most frequent prediction)
    most_common = Counter(predictions_log).most_common(1)[0]
    running_accuracy = most_common[1] / frame_count * 100

    # Display prediction and accuracy
    cv2.putText(frame, f'State: {label} ({confidence:.2f})', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f'Accuracy: {running_accuracy:.2f}%', (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow('Focus Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
