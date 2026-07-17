from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import numpy as np

def calculate_metrics(output, target):
    output = output.transpose(1, 2, 0)
    target = target.transpose(1, 2, 0)

    psnr = peak_signal_noise_ratio(target, output, data_range=1)
    ssim = structural_similarity(target, output, channel_axis=2, data_range=1)

    return psnr, ssim
