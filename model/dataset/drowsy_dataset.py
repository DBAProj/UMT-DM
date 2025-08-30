# dataset.py

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_dataloaders(batch_size=32, num_workers=4, val_split=0.2, image_size=224):
    """
    Creates PyTorch DataLoaders for train/val from a folder structure:
      C:\\FacialMultitask\\data\\nthuddd2
        ├── drowsy
        └── notdrowsy

    Args:
        batch_size (int): Batch size for loaders.
        num_workers (int): Number of worker processes for data loading.
        val_split (float): Fraction for validation split.
        image_size (int): Image size for transforms (square).

    Returns:
        train_loader (DataLoader), val_loader (DataLoader), class_names (list[str])
    """
    data_dir = r"data/nthuddd2"

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    # Standard transforms for ImageNet-pretrained models
    data_transforms = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ]),
    }

    # Load once with labels discovered; transforms applied per split below
    full_dataset = datasets.ImageFolder(root=data_dir)
    class_names = full_dataset.classes
    print(f"Classes: {class_names}")

    # Split train/val
    total_len = len(full_dataset)
    val_len = int(total_len * val_split)
    train_len = total_len - val_len
    train_subset, val_subset = random_split(full_dataset, [train_len, val_len])


    train_subset.dataset.transform = data_transforms["train"]
    val_subset.dataset.transform = data_transforms["val"]

    # Dataloaders
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    print(f"Train samples: {train_len} | Val samples: {val_len}")
    return train_loader, val_loader, class_names

if __name__ == "__main__":
    tl, vl, names = get_dataloaders(batch_size=8)
    xb, yb = next(iter(tl))
    print("Batch shape:", xb.shape)
    print("Labels:", yb)
    print("Classes:", names)
