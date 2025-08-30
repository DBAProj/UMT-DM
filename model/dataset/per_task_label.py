import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split, ConcatDataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np


class TaskDataset(Dataset):
    """Generic wrapper for a single-task dataset"""
    def __init__(self, root, task, transform=None):
        self.root = root
        self.task = task
        self.transform = transform

        with open(os.path.join(root, "labels.txt")) as f:
            self.samples = [line.strip().split(",") for line in f]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(os.path.join(self.root, img_path)).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor([float(x) for x in label.split()])
        return {"image": image, "label": label, "task": self.task}


class MultiTaskDataset(Dataset):
    """Mixes multiple single-task datasets, remembers task index"""
    def __init__(self, datasets):
        self.datasets = ConcatDataset(datasets)
        self.task_ids = []
        for i, d in enumerate(datasets):
            self.task_ids.extend([d.task] * len(d))

    def __len__(self):
        return len(self.datasets)

    def __getitem__(self, idx):
        sample = self.datasets[idx]
        sample["task"] = self.task_ids[idx]  # overwrite with consistent task id
        return sample


def multitask_collate_fn(batch):
    """Groups data by task inside the batch, so you can mask losses"""
    images = torch.stack([b["image"] for b in batch])
    labels = [b["label"] for b in batch]
    tasks = [b["task"] for b in batch]

    # Pack labels into dict of lists (so losses can be masked task-wise)
    task_to_labels = {}
    for lbl, task in zip(labels, tasks):
        if task not in task_to_labels:
            task_to_labels[task] = []
        task_to_labels[task].append(lbl)

    # Convert labels per task into tensors
    for t in task_to_labels:
        task_to_labels[t] = torch.stack(task_to_labels[t])

    return {"images": images, "labels": task_to_labels, "tasks": tasks}


def get_dataloaders(pose_path, gaze_path, drowsy_path, batch_size=32, num_workers=4):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    pose_ds = TaskDataset(pose_path, task="pose", transform=transform)
    gaze_ds = TaskDataset(gaze_path, task="gaze", transform=transform)
    drowsy_ds = TaskDataset(drowsy_path, task="drowsy", transform=transform)

    full_ds = MultiTaskDataset([pose_ds, gaze_ds, drowsy_ds])

    # Split
    test_size = int(0.1 * len(full_ds))
    train_size = len(full_ds) - test_size
    train_ds, test_ds = random_split(full_ds, [train_size, test_size])

    val_size = int(0.1 * len(train_ds))
    final_train_size = len(train_ds) - val_size
    train_ds, val_ds = random_split(train_ds, [final_train_size, val_size])

    # --- Balanced Sampler ---
    # Count per task
    task_counts = {t: full_ds.task_ids.count(t) for t in set(full_ds.task_ids)}
    weights = [1.0 / task_counts[t] for t in full_ds.task_ids]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    # --- Dataloaders ---
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=multitask_collate_fn
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=multitask_collate_fn
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=multitask_collate_fn
    )

    return train_loader, val_loader, test_loader
