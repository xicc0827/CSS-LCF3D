"""Continuous, pi-periodic car-axis head with a separate front/back prediction."""
import torch
from torch import nn
from torch.nn import functional as F
from binned_center import QualityBinnedBoxOutput


class AxisHead(nn.Module):
    def __init__(self, original, headings):
        super().__init__()
        self.geometry = nn.Linear(original.in_features, 15)
        self.geometry.load_state_dict({k: v[:15] for k, v in original.state_dict().items()})
        self.axis = nn.Linear(original.in_features, 3)
        self.register_buffer('headings', headings.clone())

    def parts(self, features):
        geometry = self.geometry(features)
        vector = self.axis(features)
        # A cuboid footprint is invariant to a half turn.
        angle = torch.atan2(vector[:, 1], vector[:, 0]) * 0.5
        angle = angle + (vector[:, 2] > 0) * torch.pi
        residual = (angle[:, None] - self.headings + torch.pi) % (2 * torch.pi) - torch.pi
        return torch.cat((geometry, residual * (12 / torch.pi), -residual.abs()), dim=1), vector

    def forward(self, features):
        return self.parts(features)[0]

    @staticmethod
    def objective(output, vector, truth, origin, anchor):
        angle = truth[:, 6]
        axis = torch.stack(((2 * angle).cos(), (2 * angle).sin()), dim=1)
        reverse = (angle.cos() < 0).to(vector.dtype)
        labels = torch.full_like(angle, 2, dtype=torch.long)
        return (F.smooth_l1_loss(output[:, :3], truth[:, :3] - origin, beta=1/9)
                + 5 * F.smooth_l1_loss(output[:, 9:12], truth[:, 3:6] / anchor - 1, beta=1/9)
                + F.cross_entropy(output[:, 12:15], labels)
                + F.smooth_l1_loss(vector[:, :2], axis, beta=1/9)
                + F.binary_cross_entropy_with_logits(vector[:, 2], reverse))


class QualityAxisHead(AxisHead):
    quality_logit = QualityBinnedBoxOutput.quality_logit

    def __init__(self, original, headings):
        super().__init__(original, headings)
        self.quality = nn.Sequential(nn.Linear(original.in_features + original.out_features, 64),
                                     nn.ReLU(), nn.Linear(64, 1))
