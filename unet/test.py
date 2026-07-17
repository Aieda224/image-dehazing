import torch
import cv2
import os
import numpy as np
from model import UNet
from utils import calculate_metrics

# Auto create output folder
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model
model = UNet().to(device)
model.load_state_dict(torch.load("model.pth"))
model.eval()

smoke_dir = "data/test/smoke"
clean_dir = "data/test/clean"

results = []

for img_name in os.listdir(smoke_dir):

    smoke_path = os.path.join(smoke_dir, img_name)
    clean_path = os.path.join(clean_dir, img_name)

    smoke = cv2.imread(smoke_path)
    clean = cv2.imread(clean_path)

    if smoke is None or clean is None:
        continue

    # Preprocess
    smoke = cv2.resize(smoke, (256,256)) / 255.0
    clean = cv2.resize(clean, (256,256)) / 255.0

    x = torch.tensor(smoke).permute(2,0,1).unsqueeze(0).float().to(device)

    # Prediction
    with torch.no_grad():
        pred = model(x).squeeze().cpu().numpy()   # (C,H,W)

    # Metrics
    psnr, ssim = calculate_metrics(pred, clean.transpose(2,0,1))
    results.append((img_name, psnr, ssim))

    # Convert to OpenCV format
    pred_img = pred.transpose(1, 2, 0)  # (H,W,C)
    pred_img = np.clip(pred_img * 255, 0, 255).astype("uint8")

    # Save output
    cv2.imwrite(os.path.join(output_dir, img_name), pred_img)

# Print results
print("\nRESULTS:\n")
for r in results:
    print(f"{r[0]} → PSNR: {r[1]:.2f}, SSIM: {r[2]:.3f}")
