from skimage.metrics import structural_similarity as ssim
import numpy as np
import cv2
import torch
from protection.adversarial import attacker # Reuse model yang sama

def calculate_metrics(original_cv, protected_cv):
    """
    Menghitung metrik kualitas gambar dan keberhasilan serangan.
    """
    # 1. Konversi ke Grayscale untuk SSIM
    grayA = cv2.cvtColor(original_cv, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(protected_cv, cv2.COLOR_BGR2GRAY)
    
    # Hitung SSIM (Structural Similarity Index)
    # 1.0 = Identik, < 0.9 = Mulai terlihat beda
    score_ssim, _ = ssim(grayA, grayB, full=True)
    
    # 2. Cek Keyakinan AI (Attack Success)
    # Kita lihat probabilitas tertinggi sebelum dan sesudah
    
    # Preprocess
    img_tensor_orig = attacker.preprocess(original_cv).unsqueeze(0)
    img_tensor_prot = attacker.preprocess(protected_cv).unsqueeze(0)
    
    with torch.no_grad():
        # Prediksi Asli
        out_orig = attacker.model(img_tensor_orig)
        probs_orig = torch.nn.functional.softmax(out_orig[0], dim=0)
        top_prob_orig, top_class_orig = torch.max(probs_orig, 0)
        
        # Prediksi Setelah Proteksi
        out_prot = attacker.model(img_tensor_prot)
        probs_prot = torch.nn.functional.softmax(out_prot[0], dim=0)
        # Kita cek probabilitas pada class ASLI (bukan top class baru)
        # untuk melihat seberapa turun keyakinannya
        prob_after_attack = probs_prot[top_class_orig]
        
    return {
        "ssim": round(score_ssim, 4),
        "orig_conf": round(top_prob_orig.item() * 100, 2),
        "new_conf": round(prob_after_attack.item() * 100, 2),
        "class_id": top_class_orig.item() # ID kelas ImageNet
    }