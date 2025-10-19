# utils.py
import io
from PIL import Image
import numpy as np
import torch

def pil_compress_gray(tensor, quality=75):
    """
    tensor: torch tensor [H,W] float in [0,1]
    returns tensor [1,H,W] float in [0,1] after Pillow JPEG compress (grayscale)
    """
    arr = (tensor.cpu().numpy() * 255.0).astype(np.uint8)
    pil = Image.fromarray(arr, mode='L')
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=int(quality))
    buf.seek(0)
    pil2 = Image.open(buf).convert('L')
    arr2 = np.array(pil2).astype(np.float32) / 255.0
    return torch.from_numpy(arr2).unsqueeze(0)
