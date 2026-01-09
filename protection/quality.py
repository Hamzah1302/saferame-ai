import cv2

def enhance_quality(image_cv):
    """
    Melakukan smoothing ringan untuk menyamarkan grain kasar dari noise,
    tapi tetap mempertahankan struktur adversarial.
    """
    # Bilateral Filter: Menghaluskan noise tapi menjaga tepi (edges)
    # d=5 (diameter pixel neighborhood), sigmaColor=75, sigmaSpace=75
    enhanced = cv2.bilateralFilter(image_cv, 5, 50, 50)
    return enhanced