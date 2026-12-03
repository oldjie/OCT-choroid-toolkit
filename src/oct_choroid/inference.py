from pathlib import Path
import numpy as np
import cv2
import torch
from .model import UNet

def normalize(image):
    image = image.astype(np.float32)
    low, high = np.percentile(image, (1, 99))
    return np.clip((image - low) / max(high - low, 1e-6), 0, 1).astype(np.float32)

def load_models(paths, device):
    models = []
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        model = UNet().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model.eval())
    if not models:
        raise ValueError('At least one checkpoint is required')
    return models

@torch.no_grad()
def predict(models, image, device, min_gap=4.0):
    original_h, original_w = image.shape
    resized = cv2.resize(normalize(image), (768, 512))
    tensor = torch.from_numpy(resized[None, None]).to(device)
    probabilities = torch.stack([torch.sigmoid(model(tensor)) for model in models]).mean(0)[0].cpu().numpy()
    curves = probabilities.argmax(axis=1).astype(np.float32)
    kernel = np.ones(21, dtype=np.float32) / 21
    curves = np.stack([np.convolve(np.pad(c, 10, mode='edge'), kernel, mode='valid') for c in curves])
    curves[1] = np.maximum(curves[1], curves[0] + 4)
    curves[2] = np.maximum(curves[2], curves[1] + 4)
    xs = np.linspace(0, 767, original_w)
    curves = np.stack([np.interp(xs, np.arange(768), c) * original_h / 512 for c in curves])
    if not np.isfinite(min_gap) or min_gap < 0 or 2 * min_gap > original_h - 1:
        raise ValueError('Minimum gap must fit inside the image height')
    curves[0] = np.clip(curves[0], 0, original_h - 1 - 2 * min_gap)
    curves[1] = np.clip(np.maximum(curves[1], curves[0] + min_gap), 0, original_h - 1 - min_gap)
    curves[2] = np.clip(np.maximum(curves[2], curves[1] + min_gap), 0, original_h - 1)
    return curves
