from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def get_subject_id_from_npz(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    return str(data["subject_id"])


def build_subject_to_files(file_paths):
    subject_to_files = {}
    for f in file_paths:
        sid = get_subject_id_from_npz(f)
        subject_to_files.setdefault(sid, []).append(f)
    return subject_to_files


def split_subjects(subject_to_files, val_split=0.15, test_split=0.15, seed=42):
    all_subjects = sorted(subject_to_files.keys())

    rng = np.random.default_rng(seed)
    shuffled_subjects = all_subjects.copy()
    rng.shuffle(shuffled_subjects)

    n_subjects = len(shuffled_subjects)
    n_test = max(1, int(n_subjects * test_split))
    n_val = max(1, int(n_subjects * val_split))
    n_train = n_subjects - n_val - n_test

    train_subjects = shuffled_subjects[:n_train]
    val_subjects = shuffled_subjects[n_train:n_train + n_val]
    test_subjects = shuffled_subjects[n_train + n_val:]

    train_files = [f for sid in train_subjects for f in subject_to_files[sid]]
    val_files = [f for sid in val_subjects for f in subject_to_files[sid]]
    test_files = [f for sid in test_subjects for f in subject_to_files[sid]]

    return train_subjects, val_subjects, test_subjects, train_files, val_files, test_files


class MRInpaintingDataset(Dataset):
    def __init__(self, file_paths, normalize="minmax", target_size=(240, 256)):
        self.file_paths = list(file_paths)
        self.normalize = normalize
        self.target_size = target_size

    def __len__(self):
        return len(self.file_paths)

    def _resize_tensor(self, x, mode="bilinear"):
        x = x.unsqueeze(0)  # (1, C, H, W)

        if mode in ["bilinear", "bicubic"]:
            x = F.interpolate(x, size=self.target_size, mode=mode, align_corners=False)
        elif mode == "nearest":
            x = F.interpolate(x, size=self.target_size, mode=mode)
        else:
            raise ValueError(f"Unsupported resize mode: {mode}")

        return x.squeeze(0)  # (C, H, W)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        data = np.load(path, allow_pickle=True)

        target = data["target"].astype(np.float32)
        mask = data["mask"].astype(np.float32)

        # Normalize both using target statistics
        mn = target.min()
        mx = target.max()

        if mx - mn < 1e-8:
            target = np.zeros_like(target, dtype=np.float32)
        else:
            target = np.clip((target - mn) / (mx - mn), 0.0, 1.0)

        target = torch.from_numpy(target).unsqueeze(0)  # (1, H, W)
        mask = torch.from_numpy(mask).unsqueeze(0)      # (1, H, W)

        # Resize first
        target = self._resize_tensor(target, mode="bilinear")
        mask = self._resize_tensor(mask, mode="nearest")
        mask = (mask > 0.5).float()

        # Create masked input AFTER resize so mask and hole align perfectly
        inp = target * (1 - mask)

        model_input = torch.cat([inp, mask], dim=0)

        return {
            "input": model_input,
            "target": target,
            "mask": mask,
            "plane": str(data["plane"]),
            "cube_size": int(data["cube_size"]),
            "subject_id": str(data["subject_id"]),
            "path": str(path),
        }


def make_dataloaders(
    data_dir,
    batch_size=8,
    val_split=0.15,
    test_split=0.15,
    seed=42,
    normalize="minmax",
    target_size=(240, 256),
):
    data_dir = Path(data_dir)
    all_files = sorted(data_dir.glob("*.npz"))

    subject_to_files = build_subject_to_files(all_files)
    train_subjects, val_subjects, test_subjects, train_files, val_files, test_files = split_subjects(
        subject_to_files,
        val_split=val_split,
        test_split=test_split,
        seed=seed,
    )

    train_dataset = MRInpaintingDataset(train_files, normalize=normalize, target_size=target_size)
    val_dataset = MRInpaintingDataset(val_files, normalize=normalize, target_size=target_size)
    test_dataset = MRInpaintingDataset(test_files, normalize=normalize, target_size=target_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    info = {
        "n_all_files": len(all_files),
        "n_subjects": len(subject_to_files),
        "train_subjects": len(train_subjects),
        "val_subjects": len(val_subjects),
        "test_subjects": len(test_subjects),
        "train_samples": len(train_files),
        "val_samples": len(val_files),
        "test_samples": len(test_files),
    }

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, info