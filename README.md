# SurfaceGuard AI

## Required checkpoint

Place the trained `effnetb0_unet.pth` beside `app.py`. The checkpoint was supplied with a .zip suffix because PyTorch uses
a ZIP-based serialization format. Do not extract the .pth file itself.
Before publishing, confirm you have permission to distribute your weights;
do not publish competition images or credentials.

## Test locally (Windows or Linux, Python 3.12)

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py effnetb0_unet.pth
python -m streamlit run app.py
```

The pinned CPU requirements target Windows/Linux x64. On macOS use the same
torch/torchvision versions without the +cpu suffix.

## Deploy to Streamlit Community Cloud

1. Put the extracted project files and the checkpoint at the root of your GitHub repository.
2. At https://share.streamlit.io/ sign in with GitHub and create an app.
3. Select your repository and branch, set the main file to `app.py`, and select Python 3.12 in Advanced settings.
4. Deploy and test with an image you are allowed to share. Check app logs if startup fails.

## Notebook fidelity

Grayscale input, INTER_AREA resize to 128 × 800 (height × width), divided by 255.
EfficientNet-B0 U-Net uses the notebook architecture and strict checkpoint loading.
Test-time augmentation averages sigmoid probabilities for identity, horizontal flip,
and vertical flip after undoing each flip. Channels follow defect_a to defect_d.
Thresholds are 0.1, 0.1, 0.2, 0.2 (strict >); minimum 8-connected areas are
25, 25, 50, 100 pixels. CPU FP32 may differ slightly from Kaggle CUDA mixed precision.
The notebook's tuned validation score is 0.7212, not a leaderboard score.
