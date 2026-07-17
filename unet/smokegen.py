import cv2
import numpy as np
import os

def add_fake_smoke(image, intensity=0.6):
    """
    intensity: 0.3 (light smoke) -> 0.9 (heavy smoke)
    """

    h, w, _ = image.shape

    # Generate random noise (smoke pattern)
    noise = np.random.normal(loc=0.5, scale=0.2, size=(h, w))
    noise = cv2.GaussianBlur(noise, (101, 101), 0)

    # Normalize transmission map
    t = np.clip(1 - intensity * noise, 0.2, 1)
    t = np.expand_dims(t, axis=2)

    # Atmospheric light (white smoke)
    A = np.ones_like(image) * 255

    # Apply haze model
    smoky = image * t + A * (1 - t)
    smoky = np.clip(smoky, 0, 255).astype(np.uint8)

    return smoky


def generate_dataset(clean_dir, output_dir, intensity=0.6):
    os.makedirs(output_dir, exist_ok=True)

    for img_name in os.listdir(clean_dir):
        path = os.path.join(clean_dir, img_name)

        img = cv2.imread(path)
        if img is None:
            continue

        img = cv2.resize(img, (256, 256))

        smoky = add_fake_smoke(img, intensity)

        cv2.imwrite(os.path.join(output_dir, img_name), smoky)

    print("Smoke dataset generated!")


if __name__ == "__main__":
    generate_dataset(
        clean_dir="data/train/clean",
        output_dir="data/train/smoke",
        intensity=0.6
    )
