import cv2
import numpy as np

def preprocess_image(img):
    
    # Gaussian Blur (Noise Reduction)
    img_blur = cv2.GaussianBlur(img, (3, 3), 0)

    # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    enhanced = clahe.apply(img_blur)

    return enhanced
