import argparse
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from scipy.ndimage import zoom
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.dataset import BaseDataSets, RandomGenerator, TwoStreamBatchSampler, random_rot_flip
from networks.net_factory import BCP_net
from utils import losses, ramps, val_2d


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", type=str, default=r"E:\Desktop\SEMI-SEG\data\PROMISE12_h5")
    parser.add_argument("--exp", type=str, default="Prostate_UniMatch_PretrainSelf")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--labeled_bs", type=int, default=4)
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--base_lr", type=float, default=0.01)
    parser.add_argument("--pre_iterations", type=int, default=1000)
    parser.add_argument("--self_iterations", type=int, default=5000)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--consistency_rampup", type=float, default=200.0)
    parser.add_argument("--conf_thresh", type=float, default=0.8)
    parser.add_argument("--cutmix_prob", type=float, default=0.5)
    parser.add_argument("--feature_perturb_weight", type=float, default=0.5)
    parser.add_argument("--val_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--snapshot_path", type=str, default="")
    parser.add_argument("--resume_self_checkpoint", type=str, default="")
    return parser.parse_args()


class UniMatchGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size
        self.jitter1 = transforms.ColorJitter(0.8, 0.8, 0.8, 0.2)
        self.jitter2 = transforms.ColorJitter(0.8, 0.8, 0.8, 0.2)

    def __call__(self, sample):
        image, label = sample["image"], sample["label"]
        x, y = image.shape
        image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image_weak, label_aug = random_rot_flip(image, label)

        weak = torch.from_numpy(image_weak.astype(np.float32)).unsqueeze(0)
        strong1 = self.jitter1(weak).type(torch.FloatTensor)
        strong2 = self.jitter2(weak).type(torch.FloatTensor)
        strong1 = strong1 + torch.clamp(0.05 * torch.randn_like(strong1), -0.1, 0.1)
        strong2 = strong2 + torch.clamp(0.05 * torch.randn_like(strong2), -0.1, 0.1)
        label_aug = torch.from_numpy(label_aug.astype(np.uint8))
        return {
            "image_weak": weak,
            "image_strong1": strong1,
            "image_strong2": strong2,
            "label_aug": label_aug,
        }


def setup_logger(snapshot_path: Path):
    snapshot_path.mkdir(parents=True, exist_ok=True)
    log_path = snapshot_path / "train.log"
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="[%(asctime)s.%(msecs)03d] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    return log_path


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_labeled_slices(root_path: str, labeled_cases: int) -> int:
    root = Path(root_path)
    train_cases = (root / "train.list").read_text(encoding="utf-8").splitlines()
    labeled_case_names = set(train_cases[:labeled_cases])
    train_slices = (root / "train_slices.list").read_text(encoding="utf-8").splitlines()
    count = 0
    for item in train_slices:
        case_name = item.split("_slice")[0]
        if case_name in labeled_case_names:
            count += 1
    if count == 0:
        raise ValueError(f"No labeled slices found for first {labeled_cases} cases in {root_path}")
    return count


def segmentation_loss(output, target, dice_loss, ce_loss):
    target = target.long()
    output_soft = F.softmax(output, dim=1)
    loss_dice = dice_loss(output_soft, target.unsqueeze(1))
    loss_ce = ce_loss(output, target)
    return 0.5 * (loss_dice + loss_ce), loss_dice, loss_ce


def get_current_consistency_weight(args, step):
    return args.consistency * ramps.sigmoid_rampup(step, args.consistency_rampup)


def build_loaders(args, labeled_slices, unimatch=False):
    transform = UniMatchGenerator(args.patch_size) if unimatch else RandomGenerator(args.patch_size)
    db_train = BaseDataSets(base_dir=args.root_path, split="train", transform=transforms.Compose([transform]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_idxs = list(range(0, labeled_slices))
    unlabeled_idxs = list(range(labeled_slices, total_slices))
    batch_sampler = TwoStreamBatchSampler(
        labeled_idxs,
        unlabeled_idxs,
        args.batch_size,
        args.batch_size - args.labeled_bs,
    )

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    trainloader = DataLoader(
        db_train,
        batch_sampler=batch_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
    )
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=0)
    return db_train, db_val, trainloader, valloader


def validate(model, valloader, num_classes, patch_size):
    model.eval()
    metric_list = 0.0
    for sampled_batch in valloader:
        metric_i = val_2d.test_single_volume(
            sampled_batch["image"],
            sampled_batch["label"],
            model,
            classes=num_classes,
            patch_size=patch_size,
        )
        metric_list += np.array(metric_i)
    metric_list = metric_list / len(valloader)
    mean_dice = float(np.mean(metric_list, axis=0)[0])
    mean_hd95 = float(np.mean(metric_list, axis=0)[1])
    model.train()
    return mean_dice, mean_hd95


def save_checkpoint(path, model, optimizer, iteration, best_dice):
    torch.save(
        {
            "net": model.state_dict(),
            "opt": optimizer.state_dict(),
            "iter": iteration,
            "best_dice": best_dice,
        },
        str(path),
    )


def move_optimizer_state_to_cuda(optimizer):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.cuda()


def load_self_checkpoint(checkpoint_path, args):
    model = BCP_net(in_chns=1, class_num=args.num_classes)
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["net"])
    optimizer.load_state_dict(checkpoint["opt"])
    move_optimizer_state_to_cuda(optimizer)
    return model, optimizer, int(checkpoint.get("iter", 0)), float(checkpoint.get("best_dice", -1.0))


def random_cutmix_bbox(height, width):
    lam = np.random.beta(4.0, 4.0)
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(height * cut_ratio)
    cut_w = int(width * cut_ratio)
    cy = np.random.randint(height)
    cx = np.random.randint(width)
    y1 = np.clip(cy - cut_h // 2, 0, height)
    y2 = np.clip(cy + cut_h // 2, 0, height)
    x1 = np.clip(cx - cut_w // 2, 0, width)
    x2 = np.clip(cx + cut_w // 2, 0, width)
    return int(y1), int(y2), int(x1), int(x2)


def apply_cutmix(images, pseudo, conf_mask, prob):
    if prob <= 0 or random.random() > prob or images.size(0) <= 1:
        return images, pseudo, conf_mask
    mixed_images = images.clone()
    mixed_pseudo = pseudo.clone()
    mixed_conf = conf_mask.clone()
    perm = torch.randperm(images.size(0), device=images.device)
    height, width = images.shape[-2:]
    for i in range(images.size(0)):
        y1, y2, x1, x2 = random_cutmix_bbox(height, width)
        if y2 <= y1 or x2 <= x1:
            continue
        j = perm[i]
        mixed_images[i, :, y1:y2, x1:x2] = images[j, :, y1:y2, x1:x2]
        mixed_pseudo[i, y1:y2, x1:x2] = pseudo[j, y1:y2, x1:x2]
        mixed_conf[i, y1:y2, x1:x2] = conf_mask[j, y1:y2, x1:x2]
    return mixed_images, mixed_pseudo, mixed_conf


def masked_ce_loss(logits, target, mask, ce_loss):
    per_pixel = ce_loss(logits, target)
    return (per_pixel * mask).sum() / (mask.sum() + 1e-6)


def train_pretrain(args, snapshot_path, trainloader, valloader, writer):
    model = BCP_net(in_chns=1, class_num=args.num_classes)
    optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    dice_loss = losses.DiceLoss(args.num_classes)
    ce_loss = CrossEntropyLoss()
    best_dice = -1.0
    iterator = iter(trainloader)

    logging.info("Start supervised pretraining for UniMatch")
    progress = tqdm(range(1, args.pre_iterations + 1), ncols=90)
    for iter_num in progress:
        try:
            sampled_batch = next(iterator)
        except StopIteration:
            iterator = iter(trainloader)
            sampled_batch = next(iterator)

        volume_batch = sampled_batch["image"].cuda()
        label_batch = sampled_batch["label"].cuda()
        images = volume_batch[: args.labeled_bs]
        labels = label_batch[: args.labeled_bs]

        output = model(images)
        loss, loss_dice, loss_ce = segmentation_loss(output, labels, dice_loss, ce_loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        writer.add_scalar("pretrain/loss", loss.item(), iter_num)
        writer.add_scalar("pretrain/loss_dice", loss_dice.item(), iter_num)
        writer.add_scalar("pretrain/loss_ce", loss_ce.item(), iter_num)
        if iter_num == 1 or iter_num % 10 == 0:
            logging.info(
                "pretrain iter %d/%d loss=%.6f dice_loss=%.6f ce=%.6f",
                iter_num,
                args.pre_iterations,
                loss.item(),
                loss_dice.item(),
                loss_ce.item(),
            )

        if iter_num % args.val_interval == 0 or iter_num == args.pre_iterations:
            mean_dice, mean_hd95 = validate(model, valloader, args.num_classes, args.patch_size)
            writer.add_scalar("pretrain/val_mean_dice", mean_dice, iter_num)
            writer.add_scalar("pretrain/val_mean_hd95", mean_hd95, iter_num)
            logging.info("pretrain val iter %d mean_dice=%.6f mean_hd95=%.6f", iter_num, mean_dice, mean_hd95)
            if mean_dice > best_dice:
                best_dice = mean_dice
                save_checkpoint(snapshot_path / "pretrain_best.pth", model, optimizer, iter_num, best_dice)

        if iter_num % args.save_interval == 0 or iter_num == args.pre_iterations:
            save_checkpoint(snapshot_path / "pretrain_latest.pth", model, optimizer, iter_num, best_dice)

    return model, optimizer


def train_self(args, snapshot_path, model, optimizer, trainloader, valloader, writer, start_iter=0, initial_best_dice=-1.0):
    dice_loss = losses.DiceLoss(args.num_classes)
    ce_loss_pixel = CrossEntropyLoss(reduction="none")
    sup_ce_loss = CrossEntropyLoss()
    best_dice = initial_best_dice
    iterator = iter(trainloader)

    logging.info("Start UniMatch weak-to-strong self-training")
    if start_iter > 0:
        logging.info("Resume self-training from iter %d with best_dice=%.6f", start_iter, best_dice)
    progress = tqdm(range(start_iter + 1, args.self_iterations + 1), ncols=90)
    for iter_num in progress:
        try:
            sampled_batch = next(iterator)
        except StopIteration:
            iterator = iter(trainloader)
            sampled_batch = next(iterator)

        weak_batch = sampled_batch["image_weak"].cuda()
        strong1_batch = sampled_batch["image_strong1"].cuda()
        strong2_batch = sampled_batch["image_strong2"].cuda()
        label_batch = sampled_batch["label_aug"].cuda()

        weak_labeled = weak_batch[: args.labeled_bs]
        label_labeled = label_batch[: args.labeled_bs]
        weak_unlabeled = weak_batch[args.labeled_bs :]
        strong1_unlabeled = strong1_batch[args.labeled_bs :]
        strong2_unlabeled = strong2_batch[args.labeled_bs :]

        output_labeled = model(weak_labeled)
        sup_loss, sup_dice, sup_ce = segmentation_loss(output_labeled, label_labeled, dice_loss, sup_ce_loss)

        with torch.no_grad():
            weak_logits = model(weak_unlabeled)
            weak_probs = F.softmax(weak_logits, dim=1)
            max_probs, pseudo_labels = torch.max(weak_probs, dim=1)
            conf_mask = (max_probs >= args.conf_thresh).float()

        strong1_unlabeled, pseudo1, mask1 = apply_cutmix(
            strong1_unlabeled, pseudo_labels, conf_mask, args.cutmix_prob
        )
        strong2_unlabeled, pseudo2, mask2 = apply_cutmix(
            strong2_unlabeled, pseudo_labels, conf_mask, args.cutmix_prob
        )

        logits_s1 = model(strong1_unlabeled)
        logits_s2 = model(strong2_unlabeled)
        logits_fp = model(weak_unlabeled)

        unsup_s1 = masked_ce_loss(logits_s1, pseudo1, mask1, ce_loss_pixel)
        unsup_s2 = masked_ce_loss(logits_s2, pseudo2, mask2, ce_loss_pixel)
        unsup_fp = masked_ce_loss(logits_fp, pseudo_labels, conf_mask, ce_loss_pixel)
        unsup_loss = 0.5 * (unsup_s1 + unsup_s2) + args.feature_perturb_weight * unsup_fp
        consistency_weight = get_current_consistency_weight(args, iter_num)
        loss = sup_loss + consistency_weight * unsup_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        lr_ = args.base_lr * (1.0 - iter_num / args.self_iterations) ** 0.9
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr_

        writer.add_scalar("self/loss", loss.item(), iter_num)
        writer.add_scalar("self/supervised_loss", sup_loss.item(), iter_num)
        writer.add_scalar("self/unsupervised_loss", unsup_loss.item(), iter_num)
        writer.add_scalar("self/unsup_strong1", unsup_s1.item(), iter_num)
        writer.add_scalar("self/unsup_strong2", unsup_s2.item(), iter_num)
        writer.add_scalar("self/unsup_feature_perturb", unsup_fp.item(), iter_num)
        writer.add_scalar("self/consistency_weight", consistency_weight, iter_num)
        writer.add_scalar("self/pseudo_mask_ratio", conf_mask.mean().item(), iter_num)
        writer.add_scalar("self/pseudo_foreground_ratio", (pseudo_labels > 0).float().mean().item(), iter_num)
        if iter_num == 1 or iter_num % 10 == 0:
            logging.info(
                "self iter %d/%d loss=%.6f sup=%.6f unsup=%.6f s1=%.6f s2=%.6f fp=%.6f weight=%.6f mask=%.6f pseudo_fg=%.6f",
                iter_num,
                args.self_iterations,
                loss.item(),
                sup_loss.item(),
                unsup_loss.item(),
                unsup_s1.item(),
                unsup_s2.item(),
                unsup_fp.item(),
                consistency_weight,
                conf_mask.mean().item(),
                (pseudo_labels > 0).float().mean().item(),
            )

        if iter_num % args.val_interval == 0 or iter_num == args.self_iterations:
            mean_dice, mean_hd95 = validate(model, valloader, args.num_classes, args.patch_size)
            writer.add_scalar("self/val_mean_dice", mean_dice, iter_num)
            writer.add_scalar("self/val_mean_hd95", mean_hd95, iter_num)
            logging.info("self val iter %d mean_dice=%.6f mean_hd95=%.6f", iter_num, mean_dice, mean_hd95)
            if mean_dice > best_dice:
                best_dice = mean_dice
                save_checkpoint(snapshot_path / "self_best.pth", model, optimizer, iter_num, best_dice)

        if iter_num % args.save_interval == 0 or iter_num == args.self_iterations:
            save_checkpoint(snapshot_path / "self_latest.pth", model, optimizer, iter_num, best_dice)


def main():
    args = parse_args()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    seed_everything(args.seed)

    if args.snapshot_path:
        snapshot_path = Path(args.snapshot_path)
    else:
        snapshot_path = Path("./model") / args.exp / f"{args.labeled_cases}_labeled_cases"
    log_path = setup_logger(snapshot_path)
    writer = SummaryWriter(str(snapshot_path / "log"))

    labeled_slices = count_labeled_slices(args.root_path, args.labeled_cases)
    db_train, db_val, pretrainloader, valloader = build_loaders(args, labeled_slices, unimatch=False)
    _, _, selfloader, _ = build_loaders(args, labeled_slices, unimatch=True)
    logging.info("args=%s", args)
    logging.info("log_path=%s", log_path)
    logging.info(
        "train_samples=%d val_cases=%d labeled_cases=%d labeled_slices=%d unlabeled_slices=%d",
        len(db_train),
        len(db_val),
        args.labeled_cases,
        labeled_slices,
        len(db_train) - labeled_slices,
    )

    if args.resume_self_checkpoint:
        model, optimizer, start_iter, best_dice = load_self_checkpoint(args.resume_self_checkpoint, args)
        logging.info(
            "Loaded self-training checkpoint %s at iter %d with best_dice=%.6f",
            args.resume_self_checkpoint,
            start_iter,
            best_dice,
        )
        if start_iter >= args.self_iterations:
            logging.info("Checkpoint iter %d already reaches target self_iterations=%d", start_iter, args.self_iterations)
        else:
            train_self(
                args,
                snapshot_path,
                model,
                optimizer,
                selfloader,
                valloader,
                writer,
                start_iter=start_iter,
                initial_best_dice=best_dice,
            )
    else:
        model, optimizer = train_pretrain(args, snapshot_path, pretrainloader, valloader, writer)
        train_self(args, snapshot_path, model, optimizer, selfloader, valloader, writer)
    writer.close()
    logging.info("Training finished")


if __name__ == "__main__":
    main()
