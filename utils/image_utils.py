import cv2
import numpy as np
from PIL import Image

def load_image(image_file):
    """Membaca file upload streamlit ke format PIL"""
    return Image.open(image_file)

def pil_to_cv2(pil_image):
    """Konversi PIL (RGB) ke OpenCV (BGR)"""
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def cv2_to_pil(cv_image):
    """Konversi OpenCV (BGR) ke PIL (RGB)"""
    return Image.fromarray(cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB))