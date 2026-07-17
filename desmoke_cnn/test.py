import torch
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import os
import matplotlib.pyplot as plt

from model import DesmokeCNN
from metrics import calculate_metrics

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
model = DesmokeCNN().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

smoke_dir = "data/test/smoke"
clean_dir = "data/test/clean"

psnr_list = []
ssim_list = []

os.makedirs("outputs", exist_ok=True)

for img_name in os.listdir(smoke_dir):
    smoke_path = os.path.join(smoke_dir, img_name)
    clean_path = os.path.join(clean_dir, img_name)

    if not os.path.exists(clean_path):
        continue

    # Load images
    input_img = Image.open(smoke_path).convert("RGB")
    target_img = Image.open(clean_path).convert("RGB")

    input_tensor = transform(input_img).unsqueeze(0).to(device)
    target_tensor = transform(target_img)

    # Prediction
    with torch.no_grad():
        output = model(input_tensor)

    output_img = output.squeeze().cpu().numpy()
    target_img_np = target_tensor.numpy()

    # Metrics
    psnr, ssim = calculate_metrics(output_img, target_img_np)
    psnr_list.append(psnr)
    ssim_list.append(ssim)

    # Save output image
    output_img_save = np.transpose(output_img, (1, 2, 0))
    plt.imshow(output_img_save)
    plt.axis('off')
    plt.savefig(f"outputs/{img_name}")
    plt.close()

    print(f"{img_name} -> PSNR: {psnr:.2f}, SSIM: {ssim:.3f}")

# Average metrics
avg_psnr = sum(psnr_list) / len(psnr_list)
avg_ssim = sum(ssim_list) / len(ssim_list)

print("\nFINAL RESULTS")
print("Average PSNR:", avg_psnr)
print("Average SSIM:", avg_ssim)
