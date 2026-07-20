import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as connected_components
from scipy.ndimage import zoom


REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = REPO_ROOT / "BCP_smoke" / "code"
sys.path.insert(0, str(CODE_ROOT))

from networks.net_factory import BCP_net  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Oracle-only diagnostic for slice-presence pseudo supervision."
    )
    parser.add_argument("--root_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    return parser.parse_args()


def largest_component(mask):
    labels, count = connected_components(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    return labels == areas.argmax()


def load_unlabeled_slices(root, labeled_cases, patch_size):
    cases = (root / "train.list").read_text(encoding="utf-8").splitlines()[labeled_cases:]
    images = []
    labels = []
    sample_ids = []
    for case in cases:
        with h5py.File(root / "data" / f"{case}.h5", "r") as h5f:
            volume = np.asarray(h5f["image"], dtype=np.float32)
            mask = np.asarray(h5f["label"], dtype=np.uint8)
        for z in range(volume.shape[0]):
            x, y = mask[z].shape
            images.append(zoom(volume[z], (patch_size[0] / x, patch_size[1] / y), order=0))
            labels.append(zoom(mask[z], (patch_size[0] / x, patch_size[1] / y), order=0) > 0)
            sample_ids.append(f"{case}_slice{z}")
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=bool), sample_ids


def safe_ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else float("nan")


def main():
    args = parse_args()
    root = Path(args.root_path)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state = checkpoint.get("ema_net", checkpoint["net"])
    model = BCP_net(in_chns=1, class_num=2)
    model.load_state_dict(state)
    model.cuda().eval()

    images, labels, sample_ids = load_unlabeled_slices(root, args.labeled_cases, args.patch_size)
    foreground_probs = []
    with torch.inference_mode():
        for start in range(0, len(images), args.batch_size):
            batch = torch.from_numpy(images[start : start + args.batch_size, None]).cuda()
            foreground_probs.append(F.softmax(model(batch), dim=1)[:, 1].cpu().numpy())
    foreground_probs = np.concatenate(foreground_probs, axis=0)

    raw_pseudo = foreground_probs >= 0.5
    pseudo = np.asarray([largest_component(mask) for mask in raw_pseudo])
    gt_present = labels.reshape(len(labels), -1).any(axis=1)
    pred_present = pseudo.reshape(len(pseudo), -1).any(axis=1)
    max_probability = foreground_probs.reshape(len(foreground_probs), -1).max(axis=1)

    true_positive_pixels = np.logical_and(pseudo, labels).sum()
    print(f"checkpoint={args.checkpoint}")
    print(f"unlabeled_cases={len(set(item.split('_slice')[0] for item in sample_ids))}")
    print(f"unlabeled_slices={len(labels)} gt_present={gt_present.sum()} gt_empty={(~gt_present).sum()}")
    print(
        "pseudo_present={} presence_precision={:.6f} presence_recall={:.6f}".format(
            pred_present.sum(),
            safe_ratio(np.logical_and(pred_present, gt_present).sum(), pred_present.sum()),
            safe_ratio(np.logical_and(pred_present, gt_present).sum(), gt_present.sum()),
        )
    )
    print(
        "pseudo_fg_pixel_precision={:.6f} pseudo_fg_pixel_recall={:.6f}".format(
            safe_ratio(true_positive_pixels, pseudo.sum()),
            safe_ratio(true_positive_pixels, labels.sum()),
        )
    )

    no_pseudo_foreground = ~pred_present
    through_plane_max = max_probability.copy()
    case_names = [item.split("_slice")[0] for item in sample_ids]
    for index in range(len(sample_ids)):
        if index > 0 and case_names[index - 1] == case_names[index]:
            through_plane_max[index] = max(through_plane_max[index], max_probability[index - 1])
        if index + 1 < len(sample_ids) and case_names[index + 1] == case_names[index]:
            through_plane_max[index] = max(through_plane_max[index], max_probability[index + 1])
    for threshold in args.thresholds:
        confident_empty = np.logical_and(no_pseudo_foreground, max_probability < threshold)
        through_plane_empty = np.logical_and(no_pseudo_foreground, through_plane_max < threshold)
        ambiguous = np.logical_and(no_pseudo_foreground, ~confident_empty)
        print(
            "threshold={:.3f} confident_empty={} empty_precision={:.6f} true_empty_coverage={:.6f} "
            "false_empty={} ambiguous={} ambiguous_gt_present={:.6f}".format(
                threshold,
                confident_empty.sum(),
                safe_ratio(np.logical_and(confident_empty, ~gt_present).sum(), confident_empty.sum()),
                safe_ratio(np.logical_and(confident_empty, ~gt_present).sum(), (~gt_present).sum()),
                np.logical_and(confident_empty, gt_present).sum(),
                ambiguous.sum(),
                safe_ratio(np.logical_and(ambiguous, gt_present).sum(), ambiguous.sum()),
            )
        )
        print(
            "threshold={:.3f} through_plane_empty={} empty_precision={:.6f} "
            "true_empty_coverage={:.6f} false_empty={}".format(
                threshold,
                through_plane_empty.sum(),
                safe_ratio(np.logical_and(through_plane_empty, ~gt_present).sum(), through_plane_empty.sum()),
                safe_ratio(np.logical_and(through_plane_empty, ~gt_present).sum(), (~gt_present).sum()),
                np.logical_and(through_plane_empty, gt_present).sum(),
            )
        )


if __name__ == "__main__":
    main()
