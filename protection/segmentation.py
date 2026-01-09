import cv2
import mediapipe as mp
import numpy as np

class Segmenter:
    def __init__(self):
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.segmenter = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1)

    def get_mask(self, image_cv):
        """
        Menghasilkan binary mask: 1 untuk manusia, 0 untuk background.
        image_cv: Gambar dalam format OpenCV (BGR)
        """
        # Konversi ke RGB untuk MediaPipe
        img_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)
        results = self.segmenter.process(img_rgb)
        
        # Ambil mask dan buat binary threshold
        mask = results.segmentation_mask
        # Threshold 0.5 artinya confidence > 50% dianggap manusia
        binary_mask = np.where(mask > 0.5, 1, 0).astype(np.uint8)
        
        return binary_mask