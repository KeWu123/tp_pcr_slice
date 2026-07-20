import random
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy import ndimage
from scipy.ndimage import zoom
from torch.utils.data import DataLoader, Dataset

from dataloaders.dataset import BaseDataSets, TwoStreamBatchSampler
from prostate.runtime import count_labeled_samples


def build_train_sample_list(base_dir, mode="listed"):
    base_dir = Path(base_dir)
    if mode == "listed":
        return (base_dir / "train_slices.list").read_text(encoding="utf-8").splitlines()

    samples = []
    for case_name in (base_dir / "train.list").read_text(encoding="utf-8").splitlines():
        with h5py.File(str(base_dir / "data" / f"{case_name}.h5"), "r") as h5f:
            depth = h5f["image"].shape[0]
        samples.extend(f"{case_name}_slice{index}" for index in range(depth))
    return samples


def _split_case_slice(sample_name):
    case_name, slice_part = sample_name.split("_slice")
    return case_name, int(slice_part)


def _random_rot_flip(stack, label):
    rotations = np.random.randint(0, 4)
    stack = np.rot90(stack, rotations, axes=(1, 2))
    label = np.rot90(label, rotations)
    axis = np.random.randint(0, 2)
    return np.flip(stack, axis=axis + 1).copy(), np.flip(label, axis=axis).copy()


def _random_rotate(stack, label):
    angle = np.random.randint(-20, 20)
    return (
        ndimage.rotate(stack, angle, axes=(1, 2), order=0, reshape=False),
        ndimage.rotate(label, angle, order=0, reshape=False),
    )


class NeighborSliceDataset(Dataset):
    def __init__(self, base_dir, patch_size, train_slice_mode="listed"):
        self.base_dir = Path(base_dir)
        self.patch_size = patch_size
        self.sample_list = build_train_sample_list(self.base_dir, train_slice_mode)
        print(f"total {len(self.sample_list)} neighbor samples")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, index):
        sample_name = self.sample_list[index]
        case_name, slice_index = _split_case_slice(sample_name)
        with h5py.File(str(self.base_dir / "data" / f"{case_name}.h5"), "r") as h5f:
            images = h5f["image"]
            labels = h5f["label"]
            left = max(slice_index - 1, 0)
            right = min(slice_index + 1, images.shape[0] - 1)
            stack = np.stack(
                [images[left], images[slice_index], images[right]],
                axis=0,
            ).astype(np.float32)
            center_label = np.asarray(labels[slice_index], dtype=np.uint8)

        if random.random() > 0.5:
            stack, center_label = _random_rot_flip(stack, center_label)
        elif random.random() > 0.5:
            stack, center_label = _random_rotate(stack, center_label)

        height, width = center_label.shape
        stack = zoom(
            stack,
            (1, self.patch_size[0] / height, self.patch_size[1] / width),
            order=0,
        )
        center_label = zoom(
            center_label,
            (self.patch_size[0] / height, self.patch_size[1] / width),
            order=0,
        )
        context = torch.from_numpy(stack.astype(np.float32))
        return {
            "context": context,
            "image": context[1:2],
            "label": torch.from_numpy(center_label.astype(np.uint8)),
            "case": sample_name,
        }


def build_neighbor_loaders(args):
    root = Path(args.root_path)
    samples = build_train_sample_list(root, args.train_slice_mode)
    train_cases = (root / "train.list").read_text(encoding="utf-8").splitlines()
    labeled_slices = count_labeled_samples(samples, train_cases, args.labeled_cases)

    train_dataset = NeighborSliceDataset(root, args.patch_size, args.train_slice_mode)
    val_dataset = BaseDataSets(base_dir=str(root), split="val")
    sampler = TwoStreamBatchSampler(
        list(range(labeled_slices)),
        list(range(labeled_slices, len(train_dataset))),
        args.batch_size,
        args.batch_size - args.labeled_bs,
    )

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    valloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    return train_dataset, val_dataset, trainloader, valloader, labeled_slices

