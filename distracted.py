import cv2
import os

CLASS_NAME = "distracted"
SAVE_PATH = r"D:\Programming\Desk buddy\distracted"
os.makedirs(SAVE_PATH, exist_ok=True)

cap = cv2.VideoCapture(1)
count = 0
total_images = 300

while count < total_images:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture - Press 's' to save", frame)
    key = cv2.waitKey(1)

    if key == ord('s'):
        filename = os.path.join(SAVE_PATH, f"{CLASS_NAME}_{count}.jpg")
        cv2.imwrite(filename, frame)
        print(f"Saved {filename}")
        count += 1

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()