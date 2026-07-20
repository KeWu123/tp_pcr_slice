import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as connected_components
from scipy.ndimage import maximum_filter, zoom


REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = REPO_ROOT / "BCP_smoke" / "code"
sys.path.insert(0, str(CODE_ROOT))

from networks.net_factory import BCP_net  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Oracle-only diagnostic for through-plane component persistence."
    )
    parser.add_argument("--root_path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--support_kernel", type=int, default=11)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4])
    return parser.parse_args()


def safe_ratio(numerator, denominator):
    return float(numerator) / float(denominator) if denominator else float("nan")


def load_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state = checkpoint.get("ema_net", checkpoint.get("net", checkpoint))
    model = BCP_net(in_chns=1, class_num=2)
    model.load_state_dict(state)
    return model.cuda().eval()


def infer_volume(model, volume, patch_size, batch_size):
    resized = []
    for image_slice in volume:
        x, y = image_slice.shape
        resized.append(zoom(image_slice, (patch_size[0] / x, patch_size[1] / y), order=0))
    resized = np.asarray(resized, dtype=np.float32)
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(resized), batch_size):
            batch = torch.from_numpy(resized[start : start + batch_size, None]).cuda()
            probabilities.append(F.softmax(model(batch), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def largest_component(mask):
    component_map, count = connected_components(mask)
    if count == 0:
        return np.zeros_like(mask, dtype=bool)
    areas = np.bincount(component_map.ravel())
    areas[0] = 0
    return component_map == areas.argmax()


def main():
    args = parse_args()
    root = Path(args.root_path)
    model = load_model(args.checkpoint)
    cases = (root / "train.list").read_text(encoding="utf-8").splitlines()[args.labeled_cases :]
    components = []
    pseudo_totals = {
        "raw": {"pred": 0, "gt": 0, "tp": 0},
        "lcc2d": {"pred": 0, "gt": 0, "tp": 0},
        "lcc3slice": {"pred": 0, "gt": 0, "tp": 0},
        "lcc3d_volume": {"pred": 0, "gt": 0, "tp": 0},
    }

    for case in cases:
        with h5py.File(root / "data" / f"{case}.h5", "r") as h5f:
            volume = np.asarray(h5f["image"], dtype=np.float32)
            labels = np.asarray(h5f["label"], dtype=np.uint8)
        probabilities = infer_volume(model, volume, args.patch_size, args.batch_size)
        resized_labels = []
        for mask_slice in labels:
            x, y = mask_slice.shape
            resized_labels.append(
                zoom(mask_slice, (args.patch_size[0] / x, args.patch_size[1] / y), order=0) > 0
            )
        resized_labels = np.asarray(resized_labels, dtype=bool)
        raw_volume = probabilities >= 0.5
        lcc3d_volume = largest_component(raw_volume)

        for z, center_probability in enumerate(probabilities):
            raw_center = raw_volume[z]
            lcc2d_center = largest_component(raw_center)
            context = np.stack(
                [
                    raw_volume[max(z - 1, 0)],
                    raw_center,
                    raw_volume[min(z + 1, len(raw_volume) - 1)],
                ],
                axis=0,
            )
            lcc3slice_center = largest_component(context)[1]
            for name, prediction in {
                "raw": raw_center,
                "lcc2d": lcc2d_center,
                "lcc3slice": lcc3slice_center,
                "lcc3d_volume": lcc3d_volume[z],
            }.items():
                pseudo_totals[name]["pred"] += int(prediction.sum())
                pseudo_totals[name]["gt"] += int(resized_labels[z].sum())
                pseudo_totals[name]["tp"] += int(np.logical_and(prediction, resized_labels[z]).sum())

            component_map, count = connected_components(raw_center)
            if count == 0:
                continue
            left = maximum_filter(probabilities[max(z - 1, 0)], size=args.support_kernel)
            right = maximum_filter(probabilities[min(z + 1, len(probabilities) - 1)], size=args.support_kernel)
            neighbor_support = np.maximum(left, right)
            areas = np.bincount(component_map.ravel())
            largest_id = int(np.argmax(areas[1:]) + 1)

            for component_id in range(1, count + 1):
                component = component_map == component_id
                area = int(component.sum())
                overlap = int(np.logical_and(component, resized_labels[z]).sum())
                components.append(
                    {
                        "area": area,
                        "overlap": overlap,
                        "is_true": overlap > 0,
                        "is_largest": component_id == largest_id,
                        "support_mean": float(neighbor_support[component].mean()),
                    }
                )

    true_components = [item for item in components if item["is_true"]]
    false_components = [item for item in components if not item["is_true"]]
    secondary = [item for item in components if not item["is_largest"]]
    secondary_false = [item for item in secondary if not item["is_true"]]
    print(f"checkpoint={args.checkpoint}")
    print(f"unlabeled_cases={len(cases)} components={len(components)}")
    print(
        "true_components={} false_components={} component_precision={:.6f}".format(
            len(true_components),
            len(false_components),
            safe_ratio(len(true_components), len(components)),
        )
    )
    print(
        "secondary_components={} secondary_false={} secondary_false_fraction={:.6f}".format(
            len(secondary),
            len(secondary_false),
            safe_ratio(len(secondary_false), len(secondary)),
        )
    )
    print(
        "support_mean_true={:.6f} support_mean_false={:.6f}".format(
            float(np.mean([item["support_mean"] for item in true_components])),
            float(np.mean([item["support_mean"] for item in false_components])),
        )
    )
    for name, totals in pseudo_totals.items():
        print(
            "pseudo={} precision={:.6f} recall={:.6f} dice={:.6f}".format(
                name,
                safe_ratio(totals["tp"], totals["pred"]),
                safe_ratio(totals["tp"], totals["gt"]),
                safe_ratio(2 * totals["tp"], totals["pred"] + totals["gt"]),
            )
        )

    true_pixels = sum(item["area"] for item in true_components)
    false_pixels = sum(item["area"] for item in false_components)
    for threshold in args.thresholds:
        supported = [item for item in components if item["support_mean"] >= threshold]
        unsupported = [item for item in components if item["support_mean"] < threshold]
        retained_true = [item for item in true_components if item["support_mean"] >= threshold]
        rejected_false = [item for item in false_components if item["support_mean"] < threshold]
        retained_true_pixels = sum(item["area"] for item in retained_true)
        rejected_false_pixels = sum(item["area"] for item in rejected_false)
        print(
            "threshold={:.3f} supported={} supported_precision={:.6f} "
            "unsupported={} unsupported_false_fraction={:.6f} "
            "true_component_recall={:.6f} false_component_rejection={:.6f} "
            "true_pixel_recall={:.6f} false_pixel_rejection={:.6f}".format(
                threshold,
                len(supported),
                safe_ratio(sum(item["is_true"] for item in supported), len(supported)),
                len(unsupported),
                safe_ratio(sum(not item["is_true"] for item in unsupported), len(unsupported)),
                safe_ratio(len(retained_true), len(true_components)),
                safe_ratio(len(rejected_false), len(false_components)),
                safe_ratio(retained_true_pixels, true_pixels),
                safe_ratio(rejected_false_pixels, false_pixels),
            )
        )


if __name__ == "__main__":
    main()
