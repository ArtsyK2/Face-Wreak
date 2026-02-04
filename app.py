import streamlit as st
import numpy as np

from helper_fns import *

Names, Embds = Load_NPZ()

# --- Embeddings file handling ---
EMBD_FILE = 'embedings.npz'
Reset_data()

models = {
    'Model 1' : 'Models\FaceWreak_v1.onnx',
    'Model 2' : 'Models\FaceWreak_v2_best.onnx'
}

cap_modes = ['Take Picture', 'Picture Upload', 'WebCam', 'VideoUpload']

#Sessions
if "camera_on" not in st.session_state:
    st.session_state.camera_on = False


st.markdown(
    "<p style='color:#bacf8f; font-size:75px;'>FACE WREAK</p>",
    unsafe_allow_html=True
)


#Settings
model_options = list(models.keys())
select_model = st.selectbox("## Select Model",
                            model_options)

col1, col2 = st.columns([3, 1])

cap_mode = col1.segmented_control('## Select Capture Mode',
                                cap_modes)

isWreak = col2.radio('## Select Mode',
                   ['Recognize Face', 'New Face Entry'],
                   index=None)

model = models[select_model]

st.write(f"Using Model: {model}")
st.write(f"Capture Mode: {cap_mode}")
st.write(f"Mode: {isWreak}")

#with st.container(border=True):


if cap_mode == 'WebCam':
    WebCapture()
if cap_mode == 'Take Picture':
    img = Take_Pic()
if cap_mode == 'Picture Upload':
    img = Upload_Pic()
    if isWreak == 'Recognize Face':
        Name, Invalid, error = Recognize(img, model)
        if Name:
            st.header(f"Person Recognized as:  {Name}")
        elif Invalid:
            st.subheader(Invalid)
        else:
            st.subheader(error)
    if isWreak == 'New Face Entry':
        Name = st.text_input("Enter Person's Name:")
        if Name != '' or Name not in Names:
            msg = New_Face(model, Name, img)
            st.write(msg)

    
if cap_mode == 'VideoUpload':
    vid = Upload_Vid()