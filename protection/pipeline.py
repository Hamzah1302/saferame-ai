from protection.segmentation import Segmenter
from protection.adversarial import apply_protection
from protection.quality import enhance_quality
from protection.evaluation import calculate_metrics

class ProtectionPipeline:
    def __init__(self):
        self.segmenter = Segmenter()

    def run(self, image_cv, intensity=5):
        # 1. Segmentasi
        mask = self.segmenter.get_mask(image_cv)
        
        # 2. FGSM Attack
        protected_raw = apply_protection(image_cv, mask, intensity)
        
        # 3. Quality Control (Opsional, hati-hati jangan sampai menghilangkan noise FGSM)
        # Kita skip enhance_quality yang agresif agar FGSM tetap efektif
        final_result = protected_raw 
        
        # 4. Evaluasi (Hitung Metrik)
        metrics = calculate_metrics(image_cv, final_result)
        
        return final_result, mask, metrics