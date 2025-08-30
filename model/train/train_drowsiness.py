# trainer.py

import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from dataset.drowsy_dataset import get_dataloaders
from model.get_resnet101 import get_model

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().view(-1, 1)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        with torch.no_grad():
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            running_corrects += (preds == labels).sum().item()
            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)

    epoch_loss = running_loss / total if total else 0.0
    epoch_acc = running_corrects / total if total else 0.0
    return epoch_loss, epoch_acc

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().view(-1, 1)

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        probs = torch.sigmoid(outputs)
        preds = (probs > 0.5).float()
        running_corrects += (preds == labels).sum().item()
        running_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)

    epoch_loss = running_loss / total if total else 0.0
    epoch_acc = running_corrects / total if total else 0.0
    return epoch_loss, epoch_acc

def main():
    # Config
    batch_size = 32
    num_workers = 0
    val_split = 0.2
    image_size = 224
    num_epochs = 15
    lr = 1e-3
    pretrained = True
    freeze_backbone = True
    weights_out = "drowsiness_resnet101.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Data
    train_loader, val_loader, class_names = get_dataloaders(
        batch_size=batch_size,
        num_workers=num_workers,
        val_split=val_split,
        image_size=image_size,
    )
    print("Classes:", class_names)

    # Model
    model = get_model(pretrained=pretrained, freeze_backbone=freeze_backbone).to(device)

    # Only optimize classifier parameters if backbone is frozen
    params_to_optimize = model.fc.parameters() if freeze_backbone else model.parameters()

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(params_to_optimize, lr=lr)

    best_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    start = time.time()

    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        print("-" * 20)

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f" Val  Loss: {val_loss:.4f} |  Val  Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            print(f"New best val acc: {best_acc:.4f}")

    elapsed = time.time() - start
    print(f"\nTraining finished in {elapsed/60:.1f}m. Best Val Acc: {best_acc:.4f}")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), weights_out)
    print(f"Saved best model to: {weights_out}")

if __name__ == "__main__":
    main()
