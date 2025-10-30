import cv2
import mediapipe as mp
import os


input_folder = r"D:\Programming\Desk buddy\dataset\distracted_class"
output_folder = r"D:\Programming\Desk buddy\cropped_dataset\cropped_distraction"
os.makedirs(output_folder, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True)

FACE_BOX = [10, 152, 234, 454]  # forehead, chin, left cheek, right cheek

for filename in os.listdir(input_folder):
    if not filename.lower().endswith(('.jpg', '.png')):
        continue

    img = cv2.imread(os.path.join(input_folder, filename))
    h, w, _ = img.shape
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            x = [int(face_landmarks.landmark[i].x * w) for i in FACE_BOX]
            y = [int(face_landmarks.landmark[i].y * h) for i in FACE_BOX]
            face_crop = img[min(y):max(y), min(x):max(x)]

            cv2.imwrite(os.path.join(output_folder, f'face_{filename}'), face_crop)

print("Distracted face cropping complete.")