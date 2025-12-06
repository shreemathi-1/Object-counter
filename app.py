import streamlit as st
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO
import os

st.set_page_config(page_title="Object Counter", layout="wide")

@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt') 

def count_objects(image, model):
    image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    results = model(image_cv, conf=0.5)
    object_count = len(results[0].boxes)
    annotated_frame = results[0].plot()
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    return annotated_frame, object_count

def main():
    st.title("Object Counter")
    st.write("Upload an image to count objects") 
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:

        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", width=700)
        
        model = load_model()
        with st.spinner('Analyzing image...'):
            annotated_image, count = count_objects(image, model)

            st.image(annotated_image, caption=f"Detected {count} objects", width=700)
            st.success(f"Found {count} objects in the image")

if __name__ == "__main__":
    main()
