import os
import cv2
import torch
from torch.utils.data import Dataset

class SmokeDataset(Dataset):
    def __init__(self, smoke_dir, clean_dir):
        self.smoke_dir = smoke_dir
        self.clean_dir = clean_dir
        self.images = os.listdir(smoke_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        name = self.images[idx]

        smoke = cv2.imread(os.path.join(self.smoke_dir, name))
        clean = cv2.imread(os.path.join(self.clean_dir, name))

        smoke = cv2.resize(smoke, (256,256))
        clean = cv2.resize(clean, (256,256))

        smoke = smoke / 255.0
        clean = clean / 255.0

        smoke = torch.tensor(smoke).permute(2,0,1).float()
        clean = torch.tensor(clean).permute(2,0,1).float()

        return smoke, clean
