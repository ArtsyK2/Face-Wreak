import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image
import onnxruntime as ort
from torchvision import transforms
from ultralytics import YOLO
import os

EMBEDDINGS_FILE = 'embedings.npz'
THRESHOLD = 0.6

YOLO_model = YOLO(os.path.join('Models', 'FaceYOLOv8.pt'))

def Load_NPZ():
    data = np.load(EMBEDDINGS_FILE)
        
    Names = data['Names'].tolist()
    Embds = data['Embeddings']
    return Names, Embds

def Add_Embd(name, embd):
    Names, Embds = Load_NPZ()

    Names = np.concatenate([Names, name])
    Embds = np.vstack([Embds, embd])

    np.savez(EMBEDDINGS_FILE, Names=Names, Embeddings=Embds)

def Process_Image(path):
    transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
                         ])
    img = Image.open(path)
    img = transform(img)
    return img

def Extract_Face_Emb(path, img):
    try:
        session = ort.InferenceSession(path)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        out_embd = session.run([output_name], {input_name : img})
        return out_embd, None
    except Exception as e:
        return None, f"Error Extracting Face Features: {str(e)}"

def Draw_faces(frame):
    faces  = YOLO_model(frame, conf=0.4, verbose=False)

    for face in faces:
        for box in face.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            cv2.rectangle(frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2)
            cv2.putText(frame,f"Face {conf: .2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2)
            cv2.putText(frame,f"Face {conf: .2f}",
                        (x1, y1 - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2)
            
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame

def WebCapture():

    start, stop = st.columns(2)
    FRAME_WINDOW = st.image([])

    if start.button('Open WebCam'):
        st.session_state.camera_on = True

    if stop.button('Close Camera'):
        st.session_state.camera_on = False

    if st.session_state.camera_on:
        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            st.write("Error While Opening WebCam")
        
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame = Draw_faces(frame)

            FRAME_WINDOW.image(frame)

            time.sleep(0.03)
        cap.release()

def Take_Pic():
    camera_choice = st.radio('## Select Camera',
                             ['Front Camera', 'Back Camera'])
    
    camera_mode = 'user' if camera_choice == 'Front Camera' else 'environment'

    img = st.camera_input('Take A Pic',
                          key='selfie',
                          camera=camera_mode)
    return img

def Upload_Pic():
     uploaded_file = st.file_uploader('Upload A Picture',
                            accept_multiple_files=False,
                            type=['jpg', 'jpeg', 'png', 'webp'])
     if uploaded_file is not None:
        img = Image.open(uploaded_file)
        return img
     
def Upload_Vid():
     uploaded_file = st.file_uploader('Upload A Picture',
                            accept_multiple_files=False,
                            type=['mp4', 'avi', 'mov'])
     if uploaded_file is not None:
        return uploaded_file

def Recognize(img, model):
    Names, Embds = Load_NPZ()

    if len(Embds) < 2:
        err = "No faces in the Database! Add new Face identities"
        return None, None, err
    
    embd, error = Extract_Face_Emb(model, img)
    if error:
        return None, None, error
    
    similarities = np.dot(Embds, embd)

    best_match_idx = np.argmax(similarities)
    best_sim = similarities[best_match_idx]

    if best_sim >= THRESHOLD:
        return Names[best_match_idx], None, None
    else:
        return None, f"Unable to Identify", None

def New_Face(file, model, name, img):
    emb1, error = Extract_Face_Emb(model, img)
    if error:
        return error
    
    Add_Embd(file, name, emb1)
    return f"Succesfully added '{name.strip()}' to the Database"