from dataclasses import dataclass

import torch
import torch.nn.functional as F

from prostate.runtime import largest_connected_component


SUPPORTED_MODES = (
    "uniform",
    "tp_pcr_slice",
    "tp_pcr_adaptive",
    "tp_pcr_consensus",
    "tp_pcr_soft_consensus",
    "tp_pcr_soft_recall",
)


@dataclass(frozen=True)
class PseudoBatch:
    target: torch.Tensor
    weight: torch.Tensor
    stats: dict


def _one_hot(target, num_classes):
    return F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).float()


def _prepare_target(output, target, num_classes):
    if target.dim() == 3:
        return _one_hot(target, num_classes), F.cross_entropy(
            output, target.long(), reduction="none"
        )
    target_one_hot = target.float()
    ce_map = -(target_one_hot * F.log_softmax(output, dim=1)).sum(dim=1)
    return target_one_hot, ce_map


def boundary_band(mask, kernel_size):
    foreground = (mask > 0).float().unsqueeze(1)
    dilated = F.max_pool2d(foreground, kernel_size, stride=1, padding=kernel_size // 2)
    eroded = 1.0 - F.max_pool2d(
        1.0 - foreground,
        kernel_size,
        stride=1,
        padding=kernel_size // 2,
    )
    return ((dilated - eroded) > 0).squeeze(1)


def through_plane_neighbor_support(left_fg, right_fg, support_kernel):
    left_support = F.max_pool2d(
        left_fg.unsqueeze(1), support_kernel, stride=1, padding=support_kernel // 2
    ).squeeze(1)
    right_support = F.max_pool2d(
        right_fg.unsqueeze(1), support_kernel, stride=1, padding=support_kernel // 2
    ).squeeze(1)
    return torch.maximum(left_support, right_support)


def through_plane_foreground_reliability(center_fg, left_fg, right_fg, support_kernel):
    neighbor_support = through_plane_neighbor_support(
        left_fg, right_fg, support_kernel
    )
    return torch.sqrt((center_fg * neighbor_support).clamp_min(1e-6))


def weighted_pseudo_loss(output, target, weight, num_classes):
    probability = F.softmax(output, dim=1)
    target_one_hot, ce_map = _prepare_target(output, target, num_classes)

    loss_ce = (ce_map * weight).sum() / (weight.sum() + 1e-6)
    class_weight = weight.unsqueeze(1)
    intersection = (probability * target_one_hot * class_weight).sum(dim=(0, 2, 3))
    denominator = (
        (probability.square() + target_one_hot.square()) * class_weight
    ).sum(dim=(0, 2, 3))
    loss_dice = 1.0 - ((2.0 * intersection + 1e-6) / (denominator + 1e-6)).mean()
    return 0.5 * (loss_dice + loss_ce), loss_dice, loss_ce


def slice_presence_conditioned_pseudo_loss(output, target, weight, num_classes, min_fg_pixels):
    probability = F.softmax(output, dim=1)
    target_one_hot, ce_map = _prepare_target(output, target, num_classes)

    loss_ce = (ce_map * weight).sum() / (weight.sum() + 1e-6)
    class_weight = weight.unsqueeze(1).expand(-1, num_classes, -1, -1).clone()
    if num_classes > 1:
        valid_foreground = foreground_slice_mask(target_one_hot, weight, min_fg_pixels)
        class_weight[:, 1] *= valid_foreground.view(-1, 1, 1)

    intersection = (probability * target_one_hot * class_weight).sum(dim=(0, 2, 3))
    denominator = (
        (probability.square() + target_one_hot.square()) * class_weight
    ).sum(dim=(0, 2, 3))
    class_loss = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    valid_class = (class_weight.sum(dim=(0, 2, 3)) > 0).float()
    loss_dice = (class_loss * valid_class).sum() / valid_class.sum().clamp_min(1.0)
    return 0.5 * (loss_dice + loss_ce), loss_dice, loss_ce


def adaptive_slice_presence_pseudo_loss(output, target, weight, num_classes, min_fg_pixels):
    probability = F.softmax(output, dim=1)
    target_one_hot, ce_map = _prepare_target(output, target, num_classes)

    loss_ce = (ce_map * weight).sum() / (weight.sum() + 1e-6)
    class_weight = weight.unsqueeze(1).expand(-1, num_classes, -1, -1).clone()
    if num_classes > 1:
        foreground_mass = (target_one_hot[:, 1] * weight).sum(dim=(1, 2))
        foreground_scale = (foreground_mass / float(min_fg_pixels)).clamp(0.0, 1.0)
        class_weight[:, 1] *= foreground_scale.view(-1, 1, 1)

    intersection = (probability * target_one_hot * class_weight).sum(dim=(0, 2, 3))
    denominator = (
        (probability.square() + target_one_hot.square()) * class_weight
    ).sum(dim=(0, 2, 3))
    class_loss = 1.0 - (2.0 * intersection + 1e-6) / (denominator + 1e-6)
    valid_class = (class_weight.sum(dim=(0, 2, 3)) > 0).float()
    loss_dice = (class_loss * valid_class).sum() / valid_class.sum().clamp_min(1.0)
    return 0.5 * (loss_dice + loss_ce), loss_dice, loss_ce


def foreground_slice_mask(target_one_hot, weight, min_fg_pixels):
    foreground_mass = (target_one_hot[:, 1] * weight).sum(dim=(1, 2))
    return foreground_mass >= min_fg_pixels


@torch.inference_mode()
def build_pseudo_batch(teacher, unlabeled_context, args):
    batch_size, _, height, width = unlabeled_context.shape
    if args.pseudo_weight_mode == "uniform":
        output = teacher(unlabeled_context[:, 1:2])
        center_probability = F.softmax(output, dim=1)
        pseudo = largest_connected_component(torch.argmax(center_probability, dim=1))
        weight = torch.ones_like(pseudo, dtype=torch.float32)
        foreground_ratio = (pseudo > 0).float().mean().item()
        return PseudoBatch(
            pseudo,
            weight,
            {
                "pseudo_fg": foreground_ratio,
                "target_fg": foreground_ratio,
                "weight": 1.0,
                "soft": 0.0,
                "ambiguous": 0.0,
                "far_bg": 0.0,
                "consensus_fg": 1.0,
            },
        )

    flat_context = unlabeled_context.reshape(batch_size * 3, 1, height, width)
    context_probability = F.softmax(teacher(flat_context), dim=1).reshape(
        batch_size, 3, args.num_classes, height, width
    )
    center_probability = context_probability[:, 1]
    pseudo = largest_connected_component(torch.argmax(center_probability, dim=1))
    foreground = pseudo > 0
    has_foreground = foreground.flatten(1).any(dim=1)
    through_plane_max = context_probability[:, :, 1].flatten(2).amax(dim=(1, 2))
    confident_empty = (~has_foreground) & (through_plane_max < args.empty_max_fg_prob)
    ambiguous = (~has_foreground) & (~confident_empty)

    dilated_foreground = F.max_pool2d(
        foreground.float().unsqueeze(1),
        args.boundary_kernel,
        stride=1,
        padding=args.boundary_kernel // 2,
    ).squeeze(1) > 0
    reliable_far_background = (
        has_foreground.view(-1, 1, 1)
        & (~dilated_foreground)
        & (center_probability[:, 1] < args.empty_max_fg_prob)
    )
    soft_boundary = boundary_band(pseudo, args.boundary_kernel) & has_foreground.view(-1, 1, 1)
    foreground_core = foreground & (~soft_boundary)

    reliability = torch.ones_like(center_probability[:, 1])
    if args.pseudo_weight_mode == "tp_pcr_consensus":
        reliability = through_plane_foreground_reliability(
            center_probability[:, 1],
            context_probability[:, 0, 1],
            context_probability[:, 2, 1],
            args.support_kernel,
        )

    target = _one_hot(pseudo, args.num_classes)
    boundary_target = center_probability.detach()
    if args.pseudo_weight_mode == "tp_pcr_soft_consensus":
        neighbor_support = through_plane_neighbor_support(
            context_probability[:, 0, 1],
            context_probability[:, 2, 1],
            args.support_kernel,
        )
        consensus_fg = torch.sqrt(
            (center_probability[:, 1] * neighbor_support).clamp_min(1e-6)
        )
        boundary_target = torch.stack((1.0 - consensus_fg, consensus_fg), dim=1)
        reliability = 1.0 - (center_probability[:, 1] - neighbor_support).abs()
    target = torch.where(soft_boundary.unsqueeze(1), boundary_target, target)
    weight = torch.zeros_like(pseudo, dtype=torch.float32)
    weight[foreground_core] = reliability[foreground_core]
    weight[soft_boundary] = args.soft_weight * reliability[soft_boundary]
    if args.pseudo_weight_mode == "tp_pcr_soft_recall":
        foreground_probability = center_probability[:, 1]
        recall_candidate = (
            has_foreground.view(-1, 1, 1)
            & (~foreground)
            & (foreground_probability >= args.empty_max_fg_prob)
            & (foreground_probability < 0.5)
        )
        recall_fg = torch.sqrt(foreground_probability.clamp_min(1e-6))
        recall_target = torch.stack((1.0 - recall_fg, recall_fg), dim=1)
        target = torch.where(recall_candidate.unsqueeze(1), recall_target, target)
        recall_weight = (
            (foreground_probability - args.empty_max_fg_prob)
            / max(0.5 - args.empty_max_fg_prob, 1e-6)
        ).clamp(0.0, 1.0)
        weight[recall_candidate] = args.soft_weight * recall_weight[recall_candidate]
    weight[reliable_far_background] = 1.0
    weight[confident_empty] = 1.0

    foreground_count = foreground.float().sum().clamp_min(1.0)
    consensus = (reliability * foreground.float()).sum() / foreground_count
    return PseudoBatch(
        target.detach(),
        weight.detach(),
        {
            "pseudo_fg": foreground.float().mean().item(),
            "target_fg": target[:, 1].mean().item(),
            "weight": weight.mean().item(),
            "soft": soft_boundary.float().mean().item(),
            "ambiguous": ambiguous.float().mean().item(),
            "far_bg": reliable_far_background.float().mean().item(),
            "consensus_fg": consensus.item(),
        },
    )
