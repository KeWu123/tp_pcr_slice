import sys
import unittest
from pathlib import Path

import torch


CODE_DIR = Path(__file__).resolve().parents[1] / "BCP_smoke" / "code"
sys.path.insert(0, str(CODE_DIR))

from prostate.pseudo import (  # noqa: E402
    foreground_slice_mask,
    slice_presence_conditioned_pseudo_loss,
    through_plane_foreground_reliability,
)


class PresenceConditionedLossTest(unittest.TestCase):
    def test_foreground_gate_is_applied_per_slice(self):
        target = torch.zeros((2, 2, 8, 8))
        target[:, 0] = 1.0
        target[0, 0, 0, :8] = 0.0
        target[0, 1, 0, :8] = 1.0
        target[1, 0, :3, :8] = 0.0
        target[1, 1, :3, :8] = 1.0

        valid = foreground_slice_mask(target, torch.ones((2, 8, 8)), 16.0)

        self.assertEqual(valid.tolist(), [False, True])

    def test_empty_slice_keeps_background_risk(self):
        target = torch.zeros((2, 8, 8), dtype=torch.long)
        weight = torch.ones((2, 8, 8))
        output = torch.zeros((2, 2, 8, 8), requires_grad=True)

        total, dice, ce = slice_presence_conditioned_pseudo_loss(output, target, weight, 2, 16.0)

        self.assertGreater(dice.item(), 0.0)
        self.assertGreater(ce.item(), 0.0)
        total.backward()
        self.assertTrue(torch.isfinite(output.grad).all())

    def test_neighbor_consensus_suppresses_isolated_foreground(self):
        center = torch.full((1, 8, 8), 0.9)
        isolated_neighbor = torch.full((1, 8, 8), 0.01)
        supported_neighbor = torch.full((1, 8, 8), 0.9)

        isolated = through_plane_foreground_reliability(
            center, isolated_neighbor, isolated_neighbor, support_kernel=3
        )
        supported = through_plane_foreground_reliability(
            center, supported_neighbor, isolated_neighbor, support_kernel=3
        )

        self.assertLess(isolated.mean().item(), 0.1)
        self.assertGreater(supported.mean().item(), 0.85)


if __name__ == "__main__":
    unittest.main()
