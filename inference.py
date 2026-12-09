from pathlib import Path
import cv2
import numpy as np
import torch
from model import EffNetUNet

HW = (128, 800)
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
THRESHOLDS = (0.1, 0.1, 0.2, 0.2)
MIN_AREAS = (25, 25, 50, 100)
CHECKPOINT = Path(__file__).resolve().parent / "effnetb0_unet.pth"

def load_model(path=CHECKPOINT):
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("arch") != "effnetb0_unet" or tuple(checkpoint.get("in_hw", ())) != HW:
        raise ValueError("Expected the EfficientNet-B0 checkpoint from your notebook (128 × 800).")
    model = EffNetUNet()
    model.load_state_dict(checkpoint["state"], strict=True)
    return model.eval()

def remove_small(mask, minimum):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels].astype(np.uint8)

@torch.inference_mode()
def predict(model, gray):
    h, w = HW
    resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(resized.astype(np.float32) / 255.0)[None, None]
    total = 0
    for dims in ((), (3,), (2,)):
        logits = model(torch.flip(x, dims) if dims else x)
        probs = logits.float().sigmoid()
        total = total + (torch.flip(probs, dims) if dims else probs)
    probs = (total / 3)[0].numpy()
    masks = np.stack([remove_small((p > t).astype(np.uint8), a)
                      for p, t, a in zip(probs, THRESHOLDS, MIN_AREAS)])
    return resized, masks
