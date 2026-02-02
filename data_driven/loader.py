import cv2
import os
import numpy as np

def load_images_from_db(db_path, max_images=5):
    images = []
    count = 0

    for root, _, files in os.walk(db_path):
        for file in files:
            if file.lower().endswith((".tif", ".tiff", ".png")):
                path = os.path.join(root, file)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue
                
                # Normalize image  for ML model consistency
                img = img.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min() + 1e-6)
                img = (img * 255).astype(np.uint8)

                images.append((path, img))
                count += 1

                if count >= max_images:
                    return images

    return images
