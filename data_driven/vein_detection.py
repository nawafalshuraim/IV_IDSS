import numpy as np
import cv2
from skimage.filters import frangi

def frangi_vessel_filter(img):

    img_float = img.astype(np.float32) / 255.0

    vesselness = frangi(
        img_float,
        scale_range=(1, 6),     # thin to medium veins
        scale_step=1,
        beta=0.3,               # strong line preference
        gamma=5,                # moderate suppression
        black_ridges=True       # veins appear darker in NIR
    )

    vesselness = cv2.GaussianBlur(vesselness, (3, 3), 0)
    # Normalize vesselness map
    vesselness = (vesselness - vesselness.min()) / (
        vesselness.max() - vesselness.min() + 1e-6
    )

    return vesselness
