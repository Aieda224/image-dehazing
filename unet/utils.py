import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_metrics(pred, target):
    pred = pred.transpose(1,2,0)
    target = target.transpose(1,2,0)

    psnr = peak_signal_noise_ratio(target, pred, data_range=1)
    ssim = structural_similarity(target, pred, channel_axis=-1, data_range=1)

    return psnr, ssim
