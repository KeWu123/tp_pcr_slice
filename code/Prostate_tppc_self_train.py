import argparse
import logging
import os
from pathlib import Path

import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from tqdm import tqdm

from networks.net_factory import BCP_net
from prostate.neighbor_data import build_neighbor_loaders
from prostate.pseudo import (
    SUPPORTED_MODES,
    adaptive_slice_presence_pseudo_loss,
    build_pseudo_batch,
    slice_presence_conditioned_pseudo_loss,
    weighted_pseudo_loss,
)
from prostate.runtime import (
    NullWriter,
    baseline_consistency_weight,
    capture_rng_state,
    move_optimizer_state,
    restore_rng_state,
    seed_everything,
    segmentation_loss,
    setup_logger,
    sigmoid_rampup,
    validate,
    validate_dice_only,
)
from utils import losses
from utils.BCP_utils import update_ema_variables


def parse_args():
    parser = argparse.ArgumentParser(description="Prostate TP-PCR self-training")
    parser.add_argument("--root_path", default=r"data\PROMISE12_h5_hybrid")
    parser.add_argument("--exp", default="Prostate_TPPCR")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--patch_size", type=int, nargs=2, default=[256, 256])
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--labeled_bs", type=int, default=4)
    parser.add_argument("--labeled_cases", type=int, default=8)
    parser.add_argument("--train_slice_mode", choices=["listed", "all"], default="listed")
    parser.add_argument("--base_lr", type=float, default=0.01)
    parser.add_argument("--self_iterations", type=int, default=3000)
    parser.add_argument("--ema_decay", type=float, default=0.99)
    parser.add_argument("--val_interval", type=int, default=500)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--snapshot_path", default="")
    parser.add_argument("--init_checkpoint", required=True)
    parser.add_argument("--resume_checkpoint", default="")
    parser.add_argument("--reset_best_on_resume", action="store_true")

    parser.add_argument("--pseudo_weight_mode", choices=SUPPORTED_MODES, default="tp_pcr_slice")
    parser.add_argument("--support_kernel", type=int, default=7)
    parser.add_argument("--boundary_kernel", type=int, default=11)
    parser.add_argument("--soft_weight", type=float, default=0.5)
    parser.add_argument("--empty_max_fg_prob", type=float, default=0.2)
    parser.add_argument("--pseudo_min_fg_pixels", type=float, default=16.0)

    parser.add_argument("--consistency_schedule", choices=["standard", "baseline"], default="standard")
    parser.add_argument("--u_weight", type=float, default=0.5)
    parser.add_argument("--rampup_iters", type=int, default=50)
    parser.add_argument("--baseline_style_schedule", action="store_true")
    parser.add_argument("--baseline_style_uniform", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--baseline_unsup_start_iter", type=int, default=1000)
    parser.add_argument("--baseline_consistency", type=float, default=0.1)
    parser.add_argument("--baseline_consistency_rampup", type=float, default=200.0)
    parser.add_argument("--baseline_consistency_scale", type=float, default=5.0)
    parser.add_argument("--baseline_ramp_epoch_divisor", type=int, default=150)

    parser.add_argument("--lr_schedule", choices=["constant", "poly"], default="constant")
    parser.add_argument("--lr_total_iterations", type=int, default=0)
    parser.add_argument("--ema_buffer_mode", choices=["copy", "ema"], default="ema")
    parser.add_argument("--fresh_optimizer", action="store_true")
    parser.add_argument("--no_tensorboard", action="store_true")
    parser.add_argument("--dice_only_val", action="store_true")
    parser.add_argument("--skip_validation", action="store_true")
    parser.add_argument("--disable_cudnn", action="store_true")
    return parser.parse_args()


def use_baseline_schedule(args) -> bool:
    return (
        args.consistency_schedule == "baseline"
        or args.baseline_style_schedule
        or (args.baseline_style_uniform and args.pseudo_weight_mode == "uniform")
    )


def consistency_weight(iteration, args) -> float:
    if use_baseline_schedule(args):
        if iteration < args.baseline_unsup_start_iter:
            return 0.0
        return baseline_consistency_weight(iteration, args)
    return args.u_weight * sigmoid_rampup(iteration, args.rampup_iters)


def create_model_optimizer(args):
    model = BCP_net(in_chns=1, class_num=args.num_classes)
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=0.0001,
    )
    return model, optimizer


def load_training_state(args):
    model, optimizer = create_model_optimizer(args)
    checkpoint_path = args.resume_checkpoint or args.init_checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["net"])
    if "opt" in checkpoint and (args.resume_checkpoint or not args.fresh_optimizer):
        optimizer.load_state_dict(checkpoint["opt"])
        move_optimizer_state(optimizer)
    return model, optimizer, checkpoint if args.resume_checkpoint else None


def save_checkpoint(path, model, teacher, optimizer, iteration, best_student, best_teacher, args):
    torch.save(
        {
            "net": model.state_dict(),
            "ema_net": teacher.state_dict(),
            "opt": optimizer.state_dict(),
            "iter": iteration,
            "best_dice": best_student,
            "best_teacher_dice": best_teacher,
            "pseudo_weight_mode": args.pseudo_weight_mode,
            "support_kernel": args.support_kernel,
            "boundary_kernel": args.boundary_kernel,
            "soft_weight": args.soft_weight,
            "empty_max_fg_prob": args.empty_max_fg_prob,
            "pseudo_min_fg_pixels": args.pseudo_min_fg_pixels,
            "consistency_schedule": "baseline" if use_baseline_schedule(args) else "standard",
            "lr_schedule": args.lr_schedule,
            **capture_rng_state(),
        },
        str(path),
    )


def evaluate_pair(model, teacher, valloader, args):
    evaluator = validate_dice_only if args.dice_only_val else validate
    student_metrics = evaluator(model, valloader, args.num_classes, args.patch_size)
    teacher_metrics = evaluator(teacher, valloader, args.num_classes, args.patch_size)
    teacher.eval()
    return student_metrics, teacher_metrics


def train(args, snapshot_path, model, optimizer, trainloader, valloader, writer, resume=None):
    teacher = BCP_net(in_chns=1, class_num=args.num_classes, ema=True)
    teacher.load_state_dict(resume.get("ema_net", model.state_dict()) if resume else model.state_dict())
    teacher.eval()
    dice_loss = losses.DiceLoss(args.num_classes)
    ce_loss = CrossEntropyLoss()
    start_iter = int(resume.get("iter", 0)) if resume else 0
    best_student = float(resume.get("best_dice", -1.0)) if resume else -1.0
    best_teacher = float(resume.get("best_teacher_dice", -1.0) or -1.0) if resume else -1.0
    if resume:
        restore_rng_state(resume)
    if resume and args.reset_best_on_resume:
        best_student = -1.0
        best_teacher = -1.0
    iterator = iter(trainloader)

    logging.info("Start mode=%s at iter=%d", args.pseudo_weight_mode, start_iter)
    if not args.skip_validation and (not resume or args.reset_best_on_resume):
        student_metrics, teacher_metrics = evaluate_pair(model, teacher, valloader, args)
        best_student, best_teacher = student_metrics[0], teacher_metrics[0]
        logging.info(
            "val iter %d student_dice=%.6f student_hd95=%.6f teacher_dice=%.6f teacher_hd95=%.6f",
            start_iter,
            *student_metrics,
            *teacher_metrics,
        )

    for iteration in tqdm(range(start_iter + 1, args.self_iterations + 1), ncols=90):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(trainloader)
            batch = next(iterator)

        context = batch["context"].cuda()
        images = batch["image"].cuda()
        labels = batch["label"].cuda()
        current_weight = consistency_weight(iteration, args)

        output = model(images)
        supervised, _, _ = segmentation_loss(
            output[: args.labeled_bs],
            labels[: args.labeled_bs],
            dice_loss,
            ce_loss,
        )
        if current_weight == 0.0:
            pseudo_loss = output.sum() * 0.0
            stats = {
                "pseudo_fg": 0.0,
                "target_fg": 0.0,
                "weight": 0.0,
                "soft": 0.0,
                "ambiguous": 0.0,
                "far_bg": 0.0,
                "consensus_fg": 0.0,
            }
        else:
            pseudo = build_pseudo_batch(teacher, context[args.labeled_bs :], args)
            target = pseudo.target.clone().detach()
            pixel_weight = pseudo.weight.clone().detach()
            if args.pseudo_weight_mode == "uniform":
                pseudo_loss, _, _ = weighted_pseudo_loss(
                    output[args.labeled_bs :], target, pixel_weight, args.num_classes
                )
            elif args.pseudo_weight_mode == "tp_pcr_adaptive":
                pseudo_loss, _, _ = adaptive_slice_presence_pseudo_loss(
                    output[args.labeled_bs :],
                    target,
                    pixel_weight,
                    args.num_classes,
                    args.pseudo_min_fg_pixels,
                )
            else:
                pseudo_loss, _, _ = slice_presence_conditioned_pseudo_loss(
                    output[args.labeled_bs :],
                    target,
                    pixel_weight,
                    args.num_classes,
                    args.pseudo_min_fg_pixels,
                )
            stats = pseudo.stats

        total = supervised + current_weight * pseudo_loss
        optimizer.zero_grad()
        total.backward()
        optimizer.step()

        buffer_alpha = args.ema_decay if args.ema_buffer_mode == "ema" else None
        update_ema_variables(model, teacher, args.ema_decay, buffer_alpha=buffer_alpha)
        teacher.eval()
        if args.lr_schedule == "poly":
            total_iterations = args.lr_total_iterations or args.self_iterations
            learning_rate = args.base_lr * (1.0 - min(iteration / total_iterations, 1.0)) ** 0.9
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
        else:
            learning_rate = optimizer.param_groups[0]["lr"]

        writer.add_scalar("self/loss", total.item(), iteration)
        writer.add_scalar("self/supervised_loss", supervised.item(), iteration)
        writer.add_scalar("self/pseudo_loss", pseudo_loss.item(), iteration)
        writer.add_scalar("self/u_weight", current_weight, iteration)
        writer.add_scalar("self/pseudo_weight_mean", stats["weight"], iteration)
        writer.add_scalar("self/pseudo_foreground_ratio", stats["pseudo_fg"], iteration)
        writer.add_scalar("self/consensus_foreground_weight", stats["consensus_fg"], iteration)
        if iteration == start_iter + 1 or iteration % 10 == 0:
            logging.info(
                (
                    "iter %d/%d loss=%.6f sup=%.6f pseudo=%.6f u=%.6f lr=%.8f "
                    "pixel_w=%.6f pseudo_fg=%.6f target_fg=%.6f consensus=%.6f "
                    "far_bg=%.6f soft=%.6f ambiguous=%.6f"
                ),
                iteration,
                args.self_iterations,
                total.item(),
                supervised.item(),
                pseudo_loss.item(),
                current_weight,
                learning_rate,
                stats["weight"],
                stats["pseudo_fg"],
                stats["target_fg"],
                stats["consensus_fg"],
                stats["far_bg"],
                stats["soft"],
                stats["ambiguous"],
            )

        if not args.skip_validation and (
            iteration % args.val_interval == 0 or iteration == args.self_iterations
        ):
            student_metrics, teacher_metrics = evaluate_pair(model, teacher, valloader, args)
            logging.info(
                "val iter %d student_dice=%.6f student_hd95=%.6f teacher_dice=%.6f teacher_hd95=%.6f",
                iteration,
                *student_metrics,
                *teacher_metrics,
            )
            if student_metrics[0] > best_student:
                best_student = student_metrics[0]
                save_checkpoint(
                    snapshot_path / "self_best.pth",
                    model,
                    teacher,
                    optimizer,
                    iteration,
                    best_student,
                    best_teacher,
                    args,
                )
            if teacher_metrics[0] > best_teacher:
                best_teacher = teacher_metrics[0]
                save_checkpoint(
                    snapshot_path / "teacher_best.pth",
                    model,
                    teacher,
                    optimizer,
                    iteration,
                    best_student,
                    best_teacher,
                    args,
                )
        if iteration % args.save_interval == 0 or iteration == args.self_iterations:
            save_checkpoint(
                snapshot_path / "self_latest.pth",
                model,
                teacher,
                optimizer,
                iteration,
                best_student,
                best_teacher,
                args,
            )


def main():
    args = parse_args()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False
    seed_everything(args.seed)

    snapshot_path = (
        Path(args.snapshot_path)
        if args.snapshot_path
        else Path("runs") / args.exp / args.pseudo_weight_mode
    )
    log_path = setup_logger(snapshot_path)
    writer = NullWriter() if args.no_tensorboard else SummaryWriter(str(snapshot_path / "log"))
    train_dataset, val_dataset, trainloader, valloader, labeled_slices = build_neighbor_loaders(args)
    logging.info("args=%s", args)
    logging.info("log_path=%s", log_path)
    logging.info(
        "train_samples=%d val_cases=%d labeled_slices=%d unlabeled_slices=%d",
        len(train_dataset),
        len(val_dataset),
        labeled_slices,
        len(train_dataset) - labeled_slices,
    )

    model, optimizer, resume = load_training_state(args)
    logging.info(
        "%s checkpoint %s",
        "Resumed" if resume else "Loaded init",
        args.resume_checkpoint or args.init_checkpoint,
    )
    train(args, snapshot_path, model, optimizer, trainloader, valloader, writer, resume)
    writer.close()
    logging.info("Training finished")


if __name__ == "__main__":
    main()
