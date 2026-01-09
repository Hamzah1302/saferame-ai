import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np

class AdversarialAttacker:
    def __init__(self):
        # Kita gunakan MobileNetV2 karena ringan untuk laptop tapi standar industri
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        self.model.eval() # Set mode evaluasi (bukan training)
        
        # Preprocessing standar untuk model Torchvision
        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        self.criterion = nn.CrossEntropyLoss()

    def generate_fgsm_noise(self, image_cv, epsilon=0.03):
        """
        Membuat noise menggunakan Fast Gradient Sign Method (FGSM).
        epsilon: Kekuatan serangan (0.01 - 0.1)
        """
        # Konversi gambar ke Tensor
        img_tensor = self.preprocess(image_cv).unsqueeze(0)
        img_tensor.requires_grad = True
        
        # 1. Forward Pass: Tanya AI ini gambar apa
        output = self.model(img_tensor)
        
        # Kita anggap prediksi awal adalah "Ground Truth" yang ingin kita hancurkan
        init_pred = output.max(1, keepdim=True)[1] 
        
        # 2. Hitung Loss
        loss = self.criterion(output, init_pred[0])
        
        # 3. Backward Pass: Hitung gradien
        self.model.zero_grad()
        loss.backward()
        
        # 4. Ambil Sign dari Data Gradien
        data_grad = img_tensor.grad.data
        sign_data_grad = data_grad.sign()
        
        # 5. Buat Noise (Perturbation)
        # Kita ingin menjauhkan gambar dari prediksi asli, jadi kita tambah noise
        # Note: Output tensor perlu dikembalikan ke format gambar (denormalize) agar bisa ditempel
        noise = sign_data_grad * epsilon
        
        # Konversi tensor noise kembali ke numpy array yang sesuai dimensi gambar asli
        noise_np = noise.squeeze().detach().numpy()
        noise_np = np.transpose(noise_np, (1, 2, 0)) # C,H,W -> H,W,C
        
        # Resize noise agar sama dengan ukuran gambar asli (karena model pakai 224x224)
        noise_resized = cv2.resize(noise_np, (image_cv.shape[1], image_cv.shape[0]))
        
        return noise_resized

import cv2

# Instance global agar tidak reload model terus menerus
attacker = AdversarialAttacker()

def apply_protection(image_cv, mask, intensity=5):
    """
    Menerapkan FGSM Noise pada area mask.
    """
    # Epsilon (Kekuatan) dikonversi dari skala 1-10 ke 0.01-0.1
    epsilon = intensity / 100.0
    
    # Generate Smart Noise (FGSM)
    noise = attacker.generate_fgsm_noise(image_cv, epsilon)
    
    # Normalisasi noise agar bisa dijumlahkan ke gambar (0-255)
    # Noise dari FGSM biasanya kecil, kita scale up sedikit agar visual efeknya pas untuk demo
    noise_scaled = noise * 255
    
    img_float = image_cv.astype(np.float32)
    
    # Tambahkan noise (Attack)
    protected_img = img_float + noise_scaled
    protected_img = np.clip(protected_img, 0, 255).astype(np.uint8)
    
    # Masking: Hanya di area manusia
    mask_3d = np.stack((mask,)*3, axis=-1)
    final_output = np.where(mask_3d == 1, protected_img, image_cv)
    
    return final_output