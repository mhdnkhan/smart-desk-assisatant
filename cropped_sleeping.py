import cv2
import mediapipe as mp
import os

input_folder = r"D:\Programming\Desk buddy\dataset\sleeping_class"
output_folder = r"D:\Programming\Desk buddy\cropped_dataset\cropped_sleep"
os.makedirs(output_folder, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

for filename in os.listdir(input_folder):
    if not filename.lower().endswith(('.jpg', '.png')):
        continue

    img = cv2.imread(os.path.join(input_folder, filename))
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            def crop_eye(indices):
                x = [int(face_landmarks.landmark[i].x * w) for i in indices]
                y = [int(face_landmarks.landmark[i].y * h) for i in indices]
                x_min, x_max = min(x), max(x)
                y_min, y_max = min(y), max(y)

                # Add padding for better context
                pad = 5
                x_min = max(x_min - pad, 0)
                x_max = min(x_max + pad, w)
                y_min = max(y_min - pad, 0)
                y_max = min(y_max + pad, h)

                eye_crop = img[y_min:y_max, x_min:x_max]
                return eye_crop if eye_crop.size > 0 else None

            left_eye = crop_eye(LEFT_EYE)
            right_eye = crop_eye(RIGHT_EYE)

            if left_eye is not None and left_eye.size > 0:
                cv2.imwrite(os.path.join(output_folder, f'left_{filename}'), left_eye)
            else:
                print(f"Skipped left eye for {filename} — empty crop.")
            
            if right_eye is not None and right_eye.size > 0:
                cv2.imwrite(os.path.join(output_folder, f'right_{filename}'), right_eye)
            else:
                print(f"Skipped right eye for {filename} — empty crop.")
    else:
        print("No face detected")

print("Sleeping eye cropping complete.")