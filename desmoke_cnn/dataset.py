import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

class SmokeDataset(Dataset):
    def __init__(self, smoke_dir, clean_dir):
        self.smoke_dir = smoke_dir
        self.clean_dir = clean_dir
        self.images = os.listdir(smoke_dir)

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        name = self.images[idx]

        smoke_path = os.path.join(self.smoke_dir, name)
        clean_path = os.path.join(self.clean_dir, name)

        smoke = Image.open(smoke_path).convert("RGB")
        clean = Image.open(clean_path).convert("RGB")

        return self.transform(smoke), self.transform(clean)
