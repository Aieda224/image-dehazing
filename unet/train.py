import torch
from torch.utils.data import DataLoader
from dataset import SmokeDataset
from model import UNet
import torch.nn as nn
from tqdm import tqdm

device = "cuda" if torch.cuda.is_available() else "cpu"

dataset = SmokeDataset("data/train/smoke", "data/train/clean")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

model = UNet().to(device)

criterion = nn.MSELoss()   # LOSS FUNCTION
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

EPOCHS = 50

for epoch in range(EPOCHS):
    loop = tqdm(loader)

    for x, y in loop:
        x, y = x.to(device), y.to(device)

        pred = model(x)
        loss = criterion(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loop.set_description(f"Epoch {epoch}")
        loop.set_postfix(loss=loss.item())

torch.save(model.state_dict(), "model.pth")
