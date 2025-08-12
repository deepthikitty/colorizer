import numpy as np
import cv2
import streamlit as st
from PIL import Image
import io
import time

# Function to convert image to byte format for downloading
def convert_img_to_bytes(img):
    is_success, buffer = cv2.imencode(".png", img)
    io_buf = io.BytesIO(buffer)
    return io_buf.getvalue()

# Function to convert to other color models
def convert_to_color_space(img, color_space):
    if color_space == "HSV":
        return cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    elif color_space == "HSL":
        return cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    elif color_space == "Lab":
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    elif color_space == "YCbCr":
        return cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    elif color_space == "XYZ":
        return cv2.cvtColor(img, cv2.COLOR_BGR2XYZ)
    elif color_space == "CMYK":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cmyk_img = 255 - img
        return cmyk_img
    return img

# Function to colorize image (using OpenCV)
def colorizer(img):
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    prototxt = "C:\\Users\\dmkm2\\Downloads\\Ai-Black-and-white-image-colorization-with-OpenCV\\Ai Black and white image colorization with OpenCV\\models\\models_colorization_deploy_v2.prototxt"
    model = "C:\\Users\\dmkm2\\Downloads\\Ai-Black-and-white-image-colorization-with-OpenCV\\Ai Black and white image colorization with OpenCV\\models\\colorization_release_v2.caffemodel"
    points = "C:\\Users\\dmkm2\\Downloads\\Ai-Black-and-white-image-colorization-with-OpenCV\\Ai Black and white image colorization with OpenCV\\models\\pts_in_hull.npy"
    net = cv2.dnn.readNetFromCaffe(prototxt, model)
    pts = np.load(points)
    class8 = net.getLayerId("class8_ab")
    conv8 = net.getLayerId("conv8_313_rh")
    pts = pts.transpose().reshape(2, 313, 1, 1)
    net.getLayer(class8).blobs = [pts.astype("float32")]
    net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]
    scaled = img.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_RGB2LAB)
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0, :, :, :].transpose((1, 2, 0))
    ab = cv2.resize(ab, (img.shape[1], img.shape[0]))
    L = cv2.split(lab)[0]
    colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2RGB)
    colorized = np.clip(colorized, 0, 1)
    colorized = (255 * colorized).astype("uint8")
    return colorized

# Function to apply manual adjustments (sharpening, noise reduction)
def apply_enhancements(image, noise_reduction, sharpness, brightness, contrast):
    if noise_reduction:
        image = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    
    if sharpness:
        kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
        image = cv2.filter2D(image, -1, kernel)
    
    # Apply brightness and contrast adjustments
    image = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    
    return image

# Image processing settings
st.write("""
          # Colorizing Black & White Image
          """
          )

st.write("This is an app to colorize your Black & White images.")

# Sidebar options
file = st.sidebar.file_uploader("Upload an image", type=["jpg", "png"], accept_multiple_files=True)
color_space = st.sidebar.selectbox("Select Color Model", ("RGB", "HSV", "HSL", "Lab", "YCbCr", "XYZ", "CMYK"))
resolution = st.sidebar.selectbox("Select Output Resolution", ["Original", "720p", "1080p"])
noise_reduction = st.sidebar.checkbox("Apply Noise Reduction")
sharpness = st.sidebar.checkbox("Apply Sharpening")
brightness = st.sidebar.slider("Brightness", min_value=-100, max_value=100, value=0)
contrast = st.sidebar.slider("Contrast", min_value=1.0, max_value=3.0, value=1.0, step=0.1)

# Progress bar for batch processing
progress_bar = st.sidebar.progress(0)

# Handle batch processing
if not file:
    st.text("You haven't uploaded an image file")
else:
    col1, col2 = st.columns(2)
    for uploaded_file in file:
        image = Image.open(uploaded_file)
        img = np.array(image)
        
        # Simulate processing time (progress bar)
        for i in range(100):
            time.sleep(0.01)  # Simulate long processing
            progress_bar.progress(i + 1)
        
        # Colorize the image
        colorized_img = colorizer(img)
        
        # Apply enhancements (Noise Reduction & Sharpening)
        colorized_img = apply_enhancements(colorized_img, noise_reduction, sharpness, brightness, contrast)
        
        # Convert to selected color space
        converted_img = convert_to_color_space(colorized_img, color_space)
        
        # Adjust resolution
        if resolution == "720p":
            converted_img = cv2.resize(converted_img, (1280, 720))
        elif resolution == "1080p":
            converted_img = cv2.resize(converted_img, (1920, 1080))
        
        with col1:
            st.text(f"Original Image: {uploaded_file.name}")
            st.image(image, use_container_width=True)
        
        with col2:
            st.text(f"Colorized Image ({color_space})")
            st.image(converted_img, use_container_width=True)

        # Download button for each image
        download_button = st.download_button(
            label="Download Colorized Image",
            data=convert_img_to_bytes(converted_img),
            file_name=f"colorized_{uploaded_file.name}",
            mime="image/png"
        )

# Animation: Add a simple animation in the app, like a loading spinner
with st.spinner("Processing your image..."):
    time.sleep(2)  # Simulate the image processing time
st.success("Image processed successfully!")

