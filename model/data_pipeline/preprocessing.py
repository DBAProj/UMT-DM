import os
import numpy as np
from PIL import Image
from torchvision import transforms
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import hydra
from omegaconf import DictConfig


def collect_image_paths(data_dir, classes):
    """Collect all (path, label) pairs from class subfolders."""
    data_dir = os.path.abspath(data_dir)

    all_files = []
    for label, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Expected folder not found: {folder}")
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        all_files.extend([(fp, label) for fp in files])

    print(f"Found {len(all_files)} images across {len(classes)} classes.")
    return all_files


def transform_image(path_label, base_transform):
    """Load and transform a single image with given transform."""
    path, label = path_label
    try:
        img = Image.open(path).convert("RGB")
        tensor = base_transform(img).numpy()
        return tensor, label, os.path.basename(path)
    except Exception as e:
        print(f"❌ Error processing {path}: {e}")
        return None


def process_in_parallel(all_files, workers, base_transform):
    """Apply transformations in parallel with progress bar."""
    results = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(transform_image, p, base_transform) for p in all_files]
        for f in tqdm(futures, total=len(all_files), desc="Preprocessing images"):
            res = f.result()
            if res is not None:
                results.append(res)
    return results


def save_as_individual_files(results, out_dir):
    """
    Save each transformed image as a .npy file.
    Also saves labels.csv for quick lookup.
    """
    os.makedirs(out_dir, exist_ok=True)

    label_entries = []
    for tensor, label, filename in results:
        npy_path = os.path.join(out_dir, filename + ".npy")
        np.save(npy_path, tensor)
        label_entries.append(f"{filename}.npy,{label}")

    # Save mapping (filename -> label)
    labels_file = os.path.join(out_dir, "labels.csv")
    with open(labels_file, "w") as f:
        f.write("file,label\n")
        f.write("\n".join(label_entries))

    print(f"✅ Saved {len(results)} samples to {out_dir}")
    print(f"   Labels saved to {labels_file}")


@hydra.main(config_path="configs", config_name="preprocessing", version_base=None)
def run_preprocessing(cfg: DictConfig):
    base_transform = transforms.Compose([
        transforms.Resize((cfg.preprocessing.img_size, cfg.preprocessing.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg.preprocessing.mean,
                             std=cfg.preprocessing.std),
    ])

    files = collect_image_paths(cfg.data.dir, cfg.data.classes)
    results = process_in_parallel(files, cfg.preprocessing.num_workers, base_transform)
    save_as_individual_files(results, cfg.preprocessing.out_dir)


if __name__ == "__main__":
    run_preprocessing()
