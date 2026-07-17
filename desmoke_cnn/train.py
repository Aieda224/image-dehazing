import torch
from torch.utils.data import DataLoader
from model import DesmokeCNN
from dataset import SmokeDataset
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dataset
dataset = SmokeDataset("data/train/smoke", "data/train/clean")
loader = DataLoader(dataset, batch_size=4, shuffle=True)

# Model
model = DesmokeCNN().to(device)

# Loss + Optimizer
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 50

for epoch in range(epochs):
    total_loss = 0

    progress_bar = tqdm(loader, desc=f"Epoch {epoch+1}/{epochs}")

    for smoke, clean in progress_bar:
        smoke, clean = smoke.to(device), clean.to(device)

        output = model(smoke)
        loss = criterion(output, clean)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        progress_bar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader)

    print(f"\nEpoch {epoch+1} Completed | Avg Loss: {avg_loss:.4f}\n")

# Save model
torch.save(model.state_dict(), "model.pth")
print("Model saved!")
