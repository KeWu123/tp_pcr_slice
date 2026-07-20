import argparse
import csv
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from medpy import metric
from scipy.ndimage import label as cc_label
from scipy.ndimage import zoom

from networks.net_factory import BCP_net


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default=r"E:\Desktop\SEMI-SEG\data\PROMISE12_h5")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=r"E:\Desktop\SEMI-SEG\runs\prostate_no_cp_ssl4mis_labeled8_pre200_self5000\self_best.pth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=r"E:\Desktop\SEMI-SEG\runs\prostate_no_cp_ssl4mis_labeled8_pre200_self5000\eval_self_best",
    )
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    parser.add_argument("--patch_size", nargs=2, type=int, default=[256, 256])
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--num_visuals", type=int, default=12)
    parser.add_argument(
        "--model_state",
        choices=["auto", "student", "teacher"],
        default="auto",
        help="Select checkpoint['net'] or checkpoint['ema_net'] when both are present.",
    )
    return parser.parse_args()


def load_model(checkpoint_path, model_state):
    model = BCP_net(in_chns=1, class_num=2)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and model_state == "teacher":
        if "ema_net" not in checkpoint:
            raise KeyError("Teacher evaluation requested but checkpoint has no 'ema_net' state")
        state_dict = checkpoint["ema_net"]
    elif isinstance(checkpoint, dict) and "net" in checkpoint:
        state_dict = checkpoint["net"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model, checkpoint


def read_cases(root_path, split):
    list_path = Path(root_path) / f"{split}.list"
    return [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def infer_volume(model, image, patch_size):
    prediction = np.zeros(image.shape, dtype=np.uint8)
    for ind in range(image.shape[0]):
        image_slice = image[ind]
        height, width = image_slice.shape
        resized = zoom(image_slice, (patch_size[0] / height, patch_size[1] / width), order=0)
        input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
        with torch.no_grad():
            output = model(input_tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            pred = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
        pred = pred.cpu().numpy().astype(np.uint8)
        prediction[ind] = zoom(pred, (height / patch_size[0], width / patch_size[1]), order=0)
    return prediction


def keep_largest_component(mask):
    labels, num = cc_label(mask.astype(np.uint8))
    if num == 0:
        return mask.astype(np.uint8)
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return (labels == counts.argmax()).astype(np.uint8)


def keep_largest_component_2d(volume):
    cleaned = np.zeros_like(volume, dtype=np.uint8)
    for ind in range(volume.shape[0]):
        cleaned[ind] = keep_largest_component(volume[ind])
    return cleaned


def calculate_metric(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    if pred.sum() > 0 and gt.sum() > 0:
        return float(metric.binary.dc(pred, gt)), float(metric.binary.hd95(pred, gt))
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0, 0.0
    return 0.0, 0.0


def normalize_for_display(image_slice):
    low, high = np.percentile(image_slice, [1, 99])
    if high <= low:
        return np.zeros_like(image_slice, dtype=np.float32)
    return np.clip((image_slice - low) / (high - low), 0, 1)


def slice_dice(pred_slice, label_slice):
    pred = pred_slice > 0
    label = label_slice > 0
    denom = pred.sum() + label.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, label).sum() / denom)


def save_visual(case_name, image, label, raw_pred, lcc_pred, out_dir):
    fg_slices = np.where(label.reshape(label.shape[0], -1).sum(axis=1) > 0)[0]
    if len(fg_slices) == 0:
        slice_id = image.shape[0] // 2
    else:
        per_slice = [slice_dice(raw_pred[i], label[i]) for i in fg_slices]
        slice_id = int(fg_slices[int(np.argsort(per_slice)[len(per_slice) // 2])])

    img = normalize_for_display(image[slice_id])
    gt = label[slice_id] > 0
    raw = raw_pred[slice_id] > 0
    lcc = lcc_pred[slice_id] > 0

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), dpi=160)
    panels = [
        ("GT", gt, "lime"),
        ("Raw pred", raw, "red"),
        ("LCC3D pred", lcc, "orange"),
    ]
    for ax, (title, mask, color) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        if gt.any() and title != "GT":
            ax.contour(gt, levels=[0.5], colors="lime", linewidths=1.0)
        if mask.any():
            ax.contour(mask, levels=[0.5], colors=color, linewidths=1.0)
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"{case_name} slice {slice_id}")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{case_name}_slice{slice_id:03d}.png", bbox_inches="tight")
    plt.close(fig)


def evaluate_split(model, root_path, split, patch_size, output_dir, num_visuals):
    rows = []
    cases = read_cases(root_path, split)
    visual_dir = output_dir / "visualizations" / split

    for idx, case_name in enumerate(cases):
        case_path = Path(root_path) / "data" / f"{case_name}.h5"
        with h5py.File(case_path, "r") as h5f:
            image = h5f["image"][:]
            label = h5f["label"][:]

        raw_pred = infer_volume(model, image, patch_size)
        lcc2d_pred = keep_largest_component_2d(raw_pred)
        lcc3d_pred = keep_largest_component(raw_pred)

        raw_dice, raw_hd95 = calculate_metric(raw_pred, label)
        lcc2d_dice, lcc2d_hd95 = calculate_metric(lcc2d_pred, label)
        lcc3d_dice, lcc3d_hd95 = calculate_metric(lcc3d_pred, label)
        rows.append(
            {
                "case": case_name,
                "raw_dice": raw_dice,
                "raw_hd95": raw_hd95,
                "lcc2d_dice": lcc2d_dice,
                "lcc2d_hd95": lcc2d_hd95,
                "lcc3d_dice": lcc3d_dice,
                "lcc3d_hd95": lcc3d_hd95,
            }
        )

        if idx < num_visuals:
            save_visual(case_name, image, label, raw_pred, lcc3d_pred, visual_dir)
        print(
            f"{split} {case_name}: raw dice={raw_dice:.6f}, "
            f"lcc2d dice={lcc2d_dice:.6f}, lcc3d dice={lcc3d_dice:.6f}"
        )

    mean_row = {"case": "mean"}
    for key in ["raw_dice", "raw_hd95", "lcc2d_dice", "lcc2d_hd95", "lcc3d_dice", "lcc3d_hd95"]:
        mean_row[key] = float(np.mean([row[key] for row in rows]))
    rows.append(mean_row)

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{split}_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{split} mean: raw dice={mean_row['raw_dice']:.6f}, lcc3d dice={mean_row['lcc3d_dice']:.6f}")
    print(f"wrote {csv_path}")
    return rows


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    model, checkpoint = load_model(args.checkpoint, args.model_state)
    if isinstance(checkpoint, dict):
        print(
            f"checkpoint iter={checkpoint.get('iter')} model_state={args.model_state} "
            f"best_dice={checkpoint.get('best_dice')} "
            f"best_teacher_dice={checkpoint.get('best_teacher_dice')}"
        )
    for split in args.splits:
        evaluate_split(model, args.root_path, split, args.patch_size, output_dir, args.num_visuals)


if __name__ == "__main__":
    main()
