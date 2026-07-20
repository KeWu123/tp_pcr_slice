import argparse
import logging
import os
import random
from pathlib import Path

import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataloaders.dataset import BaseDataSets, RandomGenerator, TwoStreamBatchSampler
from networks.net_factory import BCP_net
from prostate.runtime import (
    NullWriter,
    baseline_consistency_weight,
    capture_rng_state,
    count_labeled_samples,
    largest_connected_component,
    move_optimizer_state,
    restore_rng_state,
    seed_everything,
    segmentation_loss,
    setup_logger,
    validate,
)
from utils import losses
from utils.BCP_utils import update_ema_variables


def parse_args():
    parser = argparse.ArgumentParser(description="Prostate Mean Teacher baseline")
    parser.add_argument("--root_path", default=r"data\PROMISE12_h5_hybrid")
    parser.add_argument("--exp", default="Prostate_NoCopyPaste")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--labeled_bs", type=int, default=4)
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--base_lr", type=float, default=0.01)
    parser.add_argument("--pre_iterations", type=int, default=200)
    parser.add_argument("--self_iterations", type=int, default=5000)
    parser.add_argument("--unsup_start_iter", type=int, default=1000)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--consistency_rampup", type=float, default=200.0)
    parser.add_argument("--consistency_scale", type=float, default=5.0)
    parser.add_argument("--ramp_epoch_divisor", type=int, default=150)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--val_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--snapshot_path", default="")
    parser.add_argument("--init_pretrain_checkpoint", default="")
    parser.add_argument("--resume_self_checkpoint", default="")
    parser.add_argument("--no_tensorboard", action="store_true")
    return parser.parse_args()


def build_loaders(args):
    root = Path(args.root_path)
    train_cases = (root / "train.list").read_text(encoding="utf-8").splitlines()
    train_slices = (root / "train_slices.list").read_text(encoding="utf-8").splitlines()
    labeled_slices = count_labeled_samples(train_slices, train_cases, args.labeled_cases)

    train_dataset = BaseDataSets(
        base_dir=args.root_path,
        split="train",
        transform=transforms.Compose([RandomGenerator(args.patch_size)]),
    )
    val_dataset = BaseDataSets(base_dir=args.root_path, split="val")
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


def create_model_optimizer(args):
    model = BCP_net(in_chns=1, class_num=args.num_classes)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=0.0001,
    )
    return model, optimizer


def save_checkpoint(path, model, optimizer, iteration, best_dice, teacher=None, best_teacher=-1.0):
    state = {
        "net": model.state_dict(),
        "opt": optimizer.state_dict(),
        "iter": iteration,
        "best_dice": best_dice,
        "best_teacher_dice": best_teacher,
        **capture_rng_state(),
    }
    if teacher is not None:
        state["ema_net"] = teacher.state_dict()
    torch.save(state, str(path))


def load_checkpoint(path, args, load_optimizer=True):
    model, optimizer = create_model_optimizer(args)
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["net"])
    if load_optimizer and "opt" in checkpoint:
        optimizer.load_state_dict(checkpoint["opt"])
        move_optimizer_state(optimizer)
    return model, optimizer, checkpoint


def train_pretrain(args, snapshot_path, trainloader, valloader, writer):
    model, optimizer = create_model_optimizer(args)
    dice_loss = losses.DiceLoss(args.num_classes)
    ce_loss = CrossEntropyLoss()
    best_dice = -1.0
    iterator = iter(trainloader)

    logging.info("Start supervised pretraining")
    for iteration in tqdm(range(1, args.pre_iterations + 1), ncols=90):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(trainloader)
            batch = next(iterator)

        images = batch["image"][: args.labeled_bs].cuda()
        labels = batch["label"][: args.labeled_bs].cuda()
        total, loss_dice, loss_ce = segmentation_loss(model(images), labels, dice_loss, ce_loss)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        writer.add_scalar("pretrain/loss", total.item(), iteration)
        if iteration == 1 or iteration % 10 == 0:
            logging.info(
                "pretrain iter %d/%d loss=%.6f dice=%.6f ce=%.6f",
                iteration,
                args.pre_iterations,
                total.item(),
                loss_dice.item(),
                loss_ce.item(),
            )

        if iteration % args.val_interval == 0 or iteration == args.pre_iterations:
            mean_dice, mean_hd95 = validate(model, valloader, args.num_classes, args.patch_size)
            logging.info(
                "pretrain val iter %d mean_dice=%.6f mean_hd95=%.6f",
                iteration,
                mean_dice,
                mean_hd95,
            )
            if mean_dice > best_dice:
                best_dice = mean_dice
                save_checkpoint(snapshot_path / "pretrain_best.pth", model, optimizer, iteration, best_dice)
        if iteration % args.save_interval == 0 or iteration == args.pre_iterations:
            save_checkpoint(snapshot_path / "pretrain_latest.pth", model, optimizer, iteration, best_dice)
    return model, optimizer


def train_self(args, snapshot_path, model, optimizer, trainloader, valloader, writer, resume=None):
    teacher = BCP_net(in_chns=1, class_num=args.num_classes, ema=True)
    teacher.load_state_dict(resume.get("ema_net", model.state_dict()) if resume else model.state_dict())
    teacher.eval()
    dice_loss = losses.DiceLoss(args.num_classes)
    ce_loss = CrossEntropyLoss()
    start_iter = int(resume.get("iter", 0)) if resume else 0
    best_dice = float(resume.get("best_dice", -1.0)) if resume else -1.0
    best_teacher = float(resume.get("best_teacher_dice", -1.0) or -1.0) if resume else -1.0
    if resume:
        restore_rng_state(resume)
    iterator = iter(trainloader)

    logging.info("Start Mean Teacher self-training at iter %d", start_iter)
    for iteration in tqdm(range(start_iter + 1, args.self_iterations + 1), ncols=90):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(trainloader)
            batch = next(iterator)

        images = batch["image"].cuda()
        labels = batch["label"].cuda()
        output = model(images)
        supervised, _, _ = segmentation_loss(
            output[: args.labeled_bs],
            labels[: args.labeled_bs],
            dice_loss,
            ce_loss,
        )
        weight = baseline_consistency_weight(iteration, args)
        if iteration < args.unsup_start_iter:
            weight = 0.0
            pseudo_loss = output.sum() * 0.0
            pseudo_foreground = 0.0
        else:
            with torch.no_grad():
                teacher_output = teacher(images[args.labeled_bs :])
                pseudo = largest_connected_component(
                    torch.argmax(teacher_output.softmax(dim=1), dim=1)
                )
            pseudo_loss, _, _ = segmentation_loss(
                output[args.labeled_bs :], pseudo, dice_loss, ce_loss
            )
            pseudo_foreground = (pseudo > 0).float().mean().item()
        total = supervised + weight * pseudo_loss

        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        update_ema_variables(model, teacher, args.ema_decay, buffer_alpha=args.ema_decay)
        teacher.eval()

        writer.add_scalar("self/loss", total.item(), iteration)
        writer.add_scalar("self/supervised_loss", supervised.item(), iteration)
        writer.add_scalar("self/pseudo_loss", pseudo_loss.item(), iteration)
        writer.add_scalar("self/consistency_weight", weight, iteration)
        if iteration == 1 or iteration % 10 == 0:
            logging.info(
                "self iter %d/%d loss=%.6f sup=%.6f pseudo=%.6f weight=%.6f pseudo_fg=%.6f",
                iteration,
                args.self_iterations,
                total.item(),
                supervised.item(),
                pseudo_loss.item(),
                weight,
                pseudo_foreground,
            )

        if iteration % args.val_interval == 0 or iteration == args.self_iterations:
            student_dice, student_hd95 = validate(model, valloader, args.num_classes, args.patch_size)
            teacher_dice, teacher_hd95 = validate(teacher, valloader, args.num_classes, args.patch_size)
            teacher.eval()
            logging.info(
                "self val iter %d student_dice=%.6f student_hd95=%.6f teacher_dice=%.6f teacher_hd95=%.6f",
                iteration,
                student_dice,
                student_hd95,
                teacher_dice,
                teacher_hd95,
            )
            if student_dice > best_dice:
                best_dice = student_dice
                save_checkpoint(
                    snapshot_path / "self_best.pth",
                    model,
                    optimizer,
                    iteration,
                    best_dice,
                    teacher,
                    best_teacher,
                )
            if teacher_dice > best_teacher:
                best_teacher = teacher_dice
                save_checkpoint(
                    snapshot_path / "teacher_best.pth",
                    model,
                    optimizer,
                    iteration,
                    best_dice,
                    teacher,
                    best_teacher,
                )
        if iteration % args.save_interval == 0 or iteration == args.self_iterations:
            save_checkpoint(
                snapshot_path / "self_latest.pth",
                model,
                optimizer,
                iteration,
                best_dice,
                teacher,
                best_teacher,
            )


def main():
    args = parse_args()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    seed_everything(args.seed)
    snapshot_path = Path(args.snapshot_path) if args.snapshot_path else Path("model") / args.exp
    log_path = setup_logger(snapshot_path)
    writer = NullWriter() if args.no_tensorboard else SummaryWriter(str(snapshot_path / "log"))
    train_dataset, val_dataset, trainloader, valloader, labeled_slices = build_loaders(args)
    logging.info("args=%s", args)
    logging.info("log_path=%s", log_path)
    logging.info(
        "train_samples=%d val_cases=%d labeled_slices=%d unlabeled_slices=%d",
        len(train_dataset),
        len(val_dataset),
        labeled_slices,
        len(train_dataset) - labeled_slices,
    )

    if args.resume_self_checkpoint:
        model, optimizer, resume = load_checkpoint(args.resume_self_checkpoint, args)
        train_self(args, snapshot_path, model, optimizer, trainloader, valloader, writer, resume)
    elif args.init_pretrain_checkpoint:
        model, optimizer, _ = load_checkpoint(args.init_pretrain_checkpoint, args)
        train_self(args, snapshot_path, model, optimizer, trainloader, valloader, writer)
    else:
        model, optimizer = train_pretrain(args, snapshot_path, trainloader, valloader, writer)
        train_self(args, snapshot_path, model, optimizer, trainloader, valloader, writer)
    writer.close()
    logging.info("Training finished")


if __name__ == "__main__":
    main()
