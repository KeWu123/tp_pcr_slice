import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from scipy.ndimage import maximum_filter, zoom


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default=r"data\PROMISE12_h5_fg_gt0")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=r"runs\tppc_reliability_diagnostic_prebest")
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--max_slices", type=int, default=80)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--support_kernel", type=int, default=7)
    parser.add_argument("--num_threads", type=int, default=1)
    return parser.parse_args()


def split_case_slice(case: str):
    case_name, slice_part = case.split("_slice")
    return case_name, int(slice_part)


def largest_connected_component(mask):
    labels, count = cc_label(mask > 0)
    if count <= 0:
        return mask.astype(np.uint8)
    areas = np.bincount(labels.flat)
    areas[0] = 0
    return (labels == areas.argmax()).astype(np.uint8)


def load_model(checkpoint_path):
    code_dir = Path(__file__).resolve().parents[1] / "BCP_smoke" / "code"
    sys.path.insert(0, str(code_dir))
    from networks.unet import UNet_2d

    model = UNet_2d(in_chns=1, class_num=2)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["net"])
    model.eval()
    return model


@torch.no_grad()
def predict_prob(model, image2d, patch_size):
    x, y = image2d.shape
    resized = zoom(image2d, (patch_size[0] / x, patch_size[1] / y), order=0)
    tensor = torch.from_numpy(resized.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    output = model(tensor)
    if isinstance(output, (tuple, list)):
        output = output[0]
    prob = F.softmax(output, dim=1).squeeze(0).cpu().numpy()
    return prob


def get_unlabeled_slices(root_path, labeled_cases):
    root = Path(root_path)
    train_cases = (root / "train.list").read_text(encoding="utf-8").splitlines()
    labeled = set(train_cases[:labeled_cases])
    train_slices = (root / "train_slices.list").read_text(encoding="utf-8").splitlines()
    return [item for item in train_slices if item.split("_slice")[0] not in labeled]


def precision_at_fraction(scores, correct, fraction):
    if scores.size == 0:
        return None
    count = max(1, int(round(scores.size * fraction)))
    order = np.argsort(scores)[::-1][:count]
    return float(correct[order].mean())


def summarize_slice(slice_dice, confidence_mean, tppc_mean):
    if len(slice_dice) < 2:
        return {"corr_conf": None, "corr_tppc": None}
    dice = np.asarray(slice_dice, dtype=np.float64)
    conf = np.asarray(confidence_mean, dtype=np.float64)
    tppc = np.asarray(tppc_mean, dtype=np.float64)
    return {
        "corr_conf": float(np.corrcoef(dice, conf)[0, 1]) if np.std(conf) > 0 else None,
        "corr_tppc": float(np.corrcoef(dice, tppc)[0, 1]) if np.std(tppc) > 0 else None,
    }


def main():
    args = parse_args()
    torch.set_num_threads(args.num_threads)
    model = load_model(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unlabeled = get_unlabeled_slices(args.root_path, args.labeled_cases)[: args.max_slices]
    all_conf = []
    all_tppc = []
    all_support = []
    all_correct = []
    recall_stats = {
        "conf_band": {"cand": 0, "hit": 0, "fn": 0},
        "support_0.5": {"cand": 0, "hit": 0, "fn": 0},
        "support_0.7": {"cand": 0, "hit": 0, "fn": 0},
        "support_0.9": {"cand": 0, "hit": 0, "fn": 0},
    }
    slice_dice = []
    slice_conf_mean = []
    slice_tppc_mean = []
    slice_area_score = []
    slice_area_conf = []

    for idx, item in enumerate(unlabeled, 1):
        case_name, slice_idx = split_case_slice(item)
        with h5py.File(str(Path(args.root_path) / "data" / f"{case_name}.h5"), "r") as h5f:
            image = h5f["image"]
            label = h5f["label"]
            depth = image.shape[0]
            left = max(slice_idx - 1, 0)
            right = min(slice_idx + 1, depth - 1)
            probs = [
                predict_prob(model, np.asarray(image[left], dtype=np.float32), args.patch_size),
                predict_prob(model, np.asarray(image[slice_idx], dtype=np.float32), args.patch_size),
                predict_prob(model, np.asarray(image[right], dtype=np.float32), args.patch_size),
            ]
            gt = zoom(
                np.asarray(label[slice_idx], dtype=np.uint8),
                (args.patch_size[0] / label.shape[1], args.patch_size[1] / label.shape[2]),
                order=0,
            ) > 0

        center_fg = probs[1][1]
        pseudo = largest_connected_component((center_fg >= probs[1][0]).astype(np.uint8)).astype(bool)
        if pseudo.sum() == 0:
            continue

        left_support = maximum_filter(probs[0][1], size=args.support_kernel)
        right_support = maximum_filter(probs[2][1], size=args.support_kernel)
        support = 0.5 * (left_support + right_support)
        tppc = center_fg * support

        fn_mask = np.logical_and(gt, ~pseudo)
        recall_band = np.logical_and.reduce([~pseudo, center_fg >= 0.20, center_fg < 0.50])
        recall_stats["conf_band"]["cand"] += int(recall_band.sum())
        recall_stats["conf_band"]["hit"] += int(np.logical_and(recall_band, gt).sum())
        recall_stats["conf_band"]["fn"] += int(fn_mask.sum())
        for threshold in [0.5, 0.7, 0.9]:
            key = f"support_{threshold}"
            candidate = np.logical_and(recall_band, support >= threshold)
            recall_stats[key]["cand"] += int(candidate.sum())
            recall_stats[key]["hit"] += int(np.logical_and(candidate, gt).sum())
            recall_stats[key]["fn"] += int(fn_mask.sum())

        correct = gt[pseudo].astype(np.float32)
        conf_values = center_fg[pseudo]
        support_values = support[pseudo]
        tppc_values = tppc[pseudo]

        all_conf.append(conf_values)
        all_tppc.append(tppc_values)
        all_support.append(support_values)
        all_correct.append(correct)

        inter = np.logical_and(pseudo, gt).sum()
        dice = 0.0 if pseudo.sum() + gt.sum() == 0 else float(2.0 * inter / (pseudo.sum() + gt.sum()))
        slice_dice.append(dice)
        slice_conf_mean.append(float(conf_values.mean()))
        slice_tppc_mean.append(float(tppc_values.mean()))
        center_area = float(probs[1][1].sum())
        neighbor_area = float(0.5 * (probs[0][1].sum() + probs[2][1].sum()))
        area_score = 1.0 - abs(center_area - neighbor_area) / (center_area + neighbor_area + 1e-6)
        area_score = float(np.clip(area_score, 0.0, 1.0))
        slice_area_score.append(area_score)
        slice_area_conf.append(float(conf_values.mean()) * area_score)
        if idx % 10 == 0:
            print(f"processed {idx}/{len(unlabeled)} slices")

    conf = np.concatenate(all_conf) if all_conf else np.asarray([], dtype=np.float32)
    tppc = np.concatenate(all_tppc) if all_tppc else np.asarray([], dtype=np.float32)
    support = np.concatenate(all_support) if all_support else np.asarray([], dtype=np.float32)
    correct = np.concatenate(all_correct) if all_correct else np.asarray([], dtype=np.float32)

    result = {
        "root_path": args.root_path,
        "checkpoint": args.checkpoint,
        "slices_used": len(slice_dice),
        "pseudo_foreground_pixels": int(correct.size),
        "all_pseudo_fg_precision": float(correct.mean()) if correct.size else None,
        "confidence_precision_top90": precision_at_fraction(conf, correct, 0.90),
        "confidence_precision_top70": precision_at_fraction(conf, correct, 0.70),
        "confidence_precision_top50": precision_at_fraction(conf, correct, 0.50),
        "confidence_precision_top30": precision_at_fraction(conf, correct, 0.30),
        "confidence_precision_top20": precision_at_fraction(conf, correct, 0.20),
        "support_precision_top90": precision_at_fraction(support, correct, 0.90),
        "support_precision_top70": precision_at_fraction(support, correct, 0.70),
        "support_precision_top50": precision_at_fraction(support, correct, 0.50),
        "support_precision_top30": precision_at_fraction(support, correct, 0.30),
        "support_precision_top20": precision_at_fraction(support, correct, 0.20),
        "tppc_precision_top90": precision_at_fraction(tppc, correct, 0.90),
        "tppc_precision_top70": precision_at_fraction(tppc, correct, 0.70),
        "tppc_precision_top50": precision_at_fraction(tppc, correct, 0.50),
        "tppc_precision_top30": precision_at_fraction(tppc, correct, 0.30),
        "tppc_precision_top20": precision_at_fraction(tppc, correct, 0.20),
        "false_positive_conf_mean": float(conf[correct == 0].mean()) if np.any(correct == 0) else None,
        "false_positive_tppc_mean": float(tppc[correct == 0].mean()) if np.any(correct == 0) else None,
        "false_positive_support_mean": float(support[correct == 0].mean()) if np.any(correct == 0) else None,
        "true_positive_conf_mean": float(conf[correct == 1].mean()) if np.any(correct == 1) else None,
        "true_positive_tppc_mean": float(tppc[correct == 1].mean()) if np.any(correct == 1) else None,
        "true_positive_support_mean": float(support[correct == 1].mean()) if np.any(correct == 1) else None,
    }
    for key, value in recall_stats.items():
        cand = value["cand"]
        hit = value["hit"]
        fn = value["fn"]
        result[f"recall_expansion_{key}_pixels"] = cand
        result[f"recall_expansion_{key}_precision"] = float(hit / cand) if cand > 0 else None
        result[f"recall_expansion_{key}_fn_recall"] = float(hit / fn) if fn > 0 else None
    result.update(summarize_slice(slice_dice, slice_conf_mean, slice_tppc_mean))
    if len(slice_dice) >= 2:
        dice_arr = np.asarray(slice_dice, dtype=np.float64)
        area_arr = np.asarray(slice_area_score, dtype=np.float64)
        area_conf_arr = np.asarray(slice_area_conf, dtype=np.float64)
        result["corr_area_score"] = float(np.corrcoef(dice_arr, area_arr)[0, 1]) if np.std(area_arr) > 0 else None
        result["corr_area_conf"] = float(np.corrcoef(dice_arr, area_conf_arr)[0, 1]) if np.std(area_conf_arr) > 0 else None
        bad = dice_arr < 0.8
        result["bad_slice_count_dice_lt_0.8"] = int(bad.sum())
        result["bad_slice_area_score_mean"] = float(area_arr[bad].mean()) if np.any(bad) else None
        result["good_slice_area_score_mean"] = float(area_arr[~bad].mean()) if np.any(~bad) else None

    (output_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# TPPC reliability diagnostic",
        "",
        f"- slices used: {result['slices_used']}",
        f"- pseudo foreground pixels: {result['pseudo_foreground_pixels']}",
        f"- all pseudo-fg precision: {result['all_pseudo_fg_precision']}",
        f"- confidence precision top90/top70/top50/top30/top20: {result['confidence_precision_top90']}, {result['confidence_precision_top70']}, {result['confidence_precision_top50']}, {result['confidence_precision_top30']}, {result['confidence_precision_top20']}",
        f"- support precision top90/top70/top50/top30/top20: {result['support_precision_top90']}, {result['support_precision_top70']}, {result['support_precision_top50']}, {result['support_precision_top30']}, {result['support_precision_top20']}",
        f"- TPPC precision top90/top70/top50/top30/top20: {result['tppc_precision_top90']}, {result['tppc_precision_top70']}, {result['tppc_precision_top50']}, {result['tppc_precision_top30']}, {result['tppc_precision_top20']}",
        f"- FP mean confidence / TPPC: {result['false_positive_conf_mean']} / {result['false_positive_tppc_mean']}",
        f"- TP mean confidence / TPPC: {result['true_positive_conf_mean']} / {result['true_positive_tppc_mean']}",
        f"- FP mean support: {result['false_positive_support_mean']}",
        f"- TP mean support: {result['true_positive_support_mean']}",
        f"- slice Dice corr with confidence / TPPC: {result['corr_conf']} / {result['corr_tppc']}",
        f"- slice Dice corr with area score / area*confidence: {result.get('corr_area_score')} / {result.get('corr_area_conf')}",
        f"- bad slice count dice<0.8: {result.get('bad_slice_count_dice_lt_0.8')}",
        f"- bad/good area score mean: {result.get('bad_slice_area_score_mean')} / {result.get('good_slice_area_score_mean')}",
        f"- recall band precision / FN recall: {result.get('recall_expansion_conf_band_precision')} / {result.get('recall_expansion_conf_band_fn_recall')}",
        f"- support>=0.5 precision / FN recall: {result.get('recall_expansion_support_0.5_precision')} / {result.get('recall_expansion_support_0.5_fn_recall')}",
        f"- support>=0.7 precision / FN recall: {result.get('recall_expansion_support_0.7_precision')} / {result.get('recall_expansion_support_0.7_fn_recall')}",
        f"- support>=0.9 precision / FN recall: {result.get('recall_expansion_support_0.9_precision')} / {result.get('recall_expansion_support_0.9_fn_recall')}",
        "",
        "Note: this is an oracle diagnostic only. Ground truth is used for analysis, not for training.",
    ]
    (output_dir / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
