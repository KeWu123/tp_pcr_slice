import logging
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label as cc_label
from scipy.ndimage import zoom

from utils import val_2d


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        return None

    def close(self):
        return None


def setup_logger(snapshot_path: Path) -> Path:
    snapshot_path.mkdir(parents=True, exist_ok=True)
    log_path = snapshot_path / "train.log"
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    return log_path


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_labeled_samples(sample_names, train_case_names, labeled_cases: int) -> int:
    labeled_case_names = set(train_case_names[:labeled_cases])
    count = sum(name.split("_slice")[0] in labeled_case_names for name in sample_names)
    if count == 0:
        raise ValueError(f"No labeled slices found for the first {labeled_cases} cases")
    return count


def largest_connected_component(mask_tensor: torch.Tensor) -> torch.Tensor:
    cleaned = []
    for sample in mask_tensor.detach().cpu().numpy():
        labels, count = cc_label(sample > 0)
        if count > 0:
            areas = np.bincount(labels.flat)
            areas[0] = 0
            sample = labels == areas.argmax()
        cleaned.append(sample.astype(np.uint8))
    return torch.from_numpy(np.asarray(cleaned)).long().to(mask_tensor.device)


def segmentation_loss(output, target, dice_loss, ce_loss):
    target = target.long()
    probability = F.softmax(output, dim=1)
    loss_dice = dice_loss(probability, target.unsqueeze(1))
    loss_ce = ce_loss(output, target)
    return 0.5 * (loss_dice + loss_ce), loss_dice, loss_ce


def sigmoid_rampup(current, rampup_length) -> float:
    if rampup_length <= 0:
        return 1.0
    progress = min(float(current) / float(rampup_length), 1.0)
    return float(math.exp(-5.0 * (1.0 - progress) ** 2))


def baseline_consistency_weight(iteration: int, args) -> float:
    divisor = getattr(args, "baseline_ramp_epoch_divisor", getattr(args, "ramp_epoch_divisor", 150))
    consistency = getattr(args, "baseline_consistency", getattr(args, "consistency", 0.1))
    rampup = getattr(args, "baseline_consistency_rampup", getattr(args, "consistency_rampup", 200.0))
    scale = getattr(args, "baseline_consistency_scale", getattr(args, "consistency_scale", 5.0))
    ramp_epoch = iteration // max(divisor, 1)
    return (
        scale
        * consistency
        * sigmoid_rampup(ramp_epoch, rampup)
    )


def validate(model, valloader, num_classes, patch_size):
    was_training = model.training
    model.eval()
    metrics = 0.0
    for batch in valloader:
        metrics += np.asarray(
            val_2d.test_single_volume(
                batch["image"],
                batch["label"],
                model,
                classes=num_classes,
                patch_size=patch_size,
            )
        )
    metrics /= len(valloader)
    model.train(was_training)
    return float(np.mean(metrics, axis=0)[0]), float(np.mean(metrics, axis=0)[1])


def _dice(prediction, target) -> float:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    if prediction.sum() == 0 and target.sum() == 0:
        return 1.0
    if prediction.sum() == 0 or target.sum() == 0:
        return 0.0
    intersection = np.logical_and(prediction, target).sum()
    return float(2.0 * intersection / (prediction.sum() + target.sum()))


def validate_dice_only(model, valloader, num_classes, patch_size):
    was_training = model.training
    model.eval()
    case_scores = []
    for batch in valloader:
        image = batch["image"].squeeze(0).cpu().numpy()
        label = batch["label"].squeeze(0).cpu().numpy()
        prediction = np.zeros_like(label)
        for index, image_slice in enumerate(image):
            height, width = image_slice.shape
            resized = zoom(image_slice, (patch_size[0] / height, patch_size[1] / width), order=0)
            input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
            with torch.inference_mode():
                output = model(input_tensor)
                if isinstance(output, (tuple, list)):
                    output = output[0]
                predicted = torch.argmax(F.softmax(output, dim=1), dim=1).squeeze(0).cpu().numpy()
            prediction[index] = zoom(
                predicted,
                (height / patch_size[0], width / patch_size[1]),
                order=0,
            )
        case_scores.append(
            np.mean([_dice(prediction == cls, label == cls) for cls in range(1, num_classes)])
        )
    model.train(was_training)
    return float(np.mean(case_scores)), -1.0


def move_optimizer_state(optimizer, device="cuda") -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def capture_rng_state() -> dict:
    return {
        "python_rng": random.getstate(),
        "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(checkpoint: dict) -> None:
    if "python_rng" in checkpoint:
        random.setstate(checkpoint["python_rng"])
    if "numpy_rng" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng"])
    if "torch_rng" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng"])
    if "cuda_rng" in checkpoint:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
