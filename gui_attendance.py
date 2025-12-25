import cv2
import mediapipe as mp
import numpy as np
import os
import pandas as pd
from datetime import datetime
from tkinter import *
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------
KNOWN_FACES_DIR = "known_faces"
ATTENDANCE_FILE = "attendance.csv"
SIMILARITY_THRESHOLD = 0.92   # higher for FaceMesh

os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# ---------------- SAFE CSV ----------------
def safe_read_attendance():
    if not os.path.exists(ATTENDANCE_FILE) or os.stat(ATTENDANCE_FILE).st_size == 0:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(ATTENDANCE_FILE, index=False)
        return df
    return pd.read_csv(ATTENDANCE_FILE)

# ---------------- MEDIAPIPE ----------------
mp_face_det = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh

face_detection = mp_face_det.FaceDetection(
    model_selection=0, min_detection_confidence=0.6
)

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

# ---------------- DATA ----------------
known_embeddings = []
known_names = []

# ---------------- FACE EMBEDDING (HIGH ACCURACY) ----------------
def get_face_embedding(face_img):
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        return None

    landmarks = []
    for lm in results.multi_face_landmarks[0].landmark:
        landmarks.extend([lm.x, lm.y, lm.z])

    return np.array(landmarks)

def load_known_faces():
    known_embeddings.clear()
    known_names.clear()

    for name in os.listdir(KNOWN_FACES_DIR):
        person_path = os.path.join(KNOWN_FACES_DIR, name)
        if not os.path.isdir(person_path):
            continue

        for img in os.listdir(person_path):
            image = cv2.imread(os.path.join(person_path, img))
            if image is None:
                continue

            emb = get_face_embedding(image)
            if emb is not None:
                known_embeddings.append(emb)
                known_names.append(name)

    print("✅ Faces Loaded")

load_known_faces()

# ---------------- GUI ----------------
root = Tk()
root.title("Face Recognition Attendance (MediaPipe FaceMesh)")
root.geometry("900x650")

video_label = Label(root)
video_label.pack()

cap = cv2.VideoCapture(0)

running = False
registering = False
register_name = ""
capture_count = 0
after_id = None

# ---------------- CAMERA LOOP ----------------
def update_frame():
    global after_id, registering, capture_count

    if not running:
        return

    ret, frame = cap.read()
    if not ret:
        return

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_detection.process(rgb)

    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape

            x1 = int(bbox.xmin * w)
            y1 = int(bbox.ymin * h)
            x2 = int((bbox.xmin + bbox.width) * w)
            y2 = int((bbox.ymin + bbox.height) * h)

            face_img = frame[y1:y2, x1:x2]
            name = "Unknown"

            if face_img.size > 0:
                embedding = get_face_embedding(face_img)
                if embedding is None:
                    continue

                if known_embeddings:
                    sims = cosine_similarity([embedding], known_embeddings)[0]
                    idx = np.argmax(sims)

                    if sims[idx] > SIMILARITY_THRESHOLD:
                        name = known_names[idx]

                        df = safe_read_attendance()
                        today = datetime.now().strftime("%Y-%m-%d")

                        if not ((df["Name"] == name) & (df["Date"] == today)).any():
                            df.loc[len(df)] = [
                                name,
                                today,
                                datetime.now().strftime("%H:%M:%S"),
                            ]
                            df.to_csv(ATTENDANCE_FILE, index=False)
                            print(f"🟢 Attendance Marked: {name}")

                # REGISTER FACE
                if registering and capture_count < 5:
                    path = f"{KNOWN_FACES_DIR}/{register_name}/img{capture_count}.jpg"
                    cv2.imwrite(path, face_img)
                    capture_count += 1

                    if capture_count == 5:
                        registering = False
                        load_known_faces()
                        messagebox.showinfo("Success", "Face Registered Successfully")

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    imgtk = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    video_label.configure(image=imgtk)
    video_label.imgtk = imgtk

    after_id = root.after(10, update_frame)

# ---------------- BUTTON FUNCTIONS ----------------
def start_camera():
    global running
    if not running:
        running = True
        update_frame()

def stop_camera():
    global running, after_id
    running = False

    if after_id:
        root.after_cancel(after_id)
        after_id = None

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    imgtk = ImageTk.PhotoImage(Image.fromarray(blank))
    video_label.configure(image=imgtk)
    video_label.imgtk = imgtk

def register_face():
    global registering, register_name, capture_count
    register_name = simpledialog.askstring("Register", "Enter Name:")
    if register_name:
        os.makedirs(f"{KNOWN_FACES_DIR}/{register_name}", exist_ok=True)
        capture_count = 0
        registering = True

# ---------------- BUTTONS ----------------
btn_frame = Frame(root)
btn_frame.pack(pady=20)

Button(btn_frame, text="▶ Start Attendance", width=20, command=start_camera).grid(row=0, column=0, padx=10)
Button(btn_frame, text="📸 Register Face", width=20, command=register_face).grid(row=0, column=1, padx=10)
Button(btn_frame, text="⏹ Stop Camera", width=20, command=stop_camera).grid(row=0, column=2, padx=10)

root.mainloop()

cap.release()
cv2.destroyAllWindows()
