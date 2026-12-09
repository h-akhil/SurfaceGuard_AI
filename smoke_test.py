import sys
import numpy as np
from inference import load_model, predict, remove_small, HW

mask = np.zeros((10, 10), dtype=np.uint8)
mask[1, 1] = 1
mask[5:8, 5:8] = 1
assert remove_small(mask, 4).sum() == 9

if len(sys.argv) > 1:
    model = load_model(sys.argv[1])
else:
    from model import EffNetUNet
    import torch
    torch.set_num_threads(2)
    model = EffNetUNet().eval()
    print("Using random weights for smoke test only.")
base, masks = predict(model, np.zeros(HW, dtype=np.uint8))
assert base.shape == HW and masks.shape == (4, *HW)
assert np.isin(masks, [0, 1]).all()
print("Inference produced four binary masks.")
