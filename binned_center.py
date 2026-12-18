"""PointRCNN-style bin classification and residual regression for horizontal centers."""
import torch
from torch import nn
from torch.nn import functional as F


class BinnedBoxOutput(nn.Module):
    """Return the native FrustumPointNet box code through its existing output interface."""

    def __init__(self, direct_head, training_offsets, half_range=3.0, bin_width=0.25):
        super().__init__()
        self.half_range = half_range
        self.bin_width = bin_width
        self.bin_count = round(2 * half_range / bin_width)
        self.other_outputs = nn.Linear(direct_head.in_features, direct_head.out_features - 2)
        self.center_outputs = nn.Linear(direct_head.in_features, 4 * self.bin_count)
        centers = (torch.arange(self.bin_count) + 0.5) * bin_width - half_range
        self.register_buffer('centers', centers)
        with torch.no_grad():
            self.other_outputs.weight.copy_(direct_head.weight[2:])
            self.other_outputs.bias.copy_(direct_head.bias[2:])
            nn.init.normal_(self.center_outputs.weight, std=0.001)
            nn.init.zeros_(self.center_outputs.bias)
            # Initialize location probabilities from the training split alone.
            targets = self.bin_targets(training_offsets)
            for axis in range(2):
                counts = torch.bincount(targets[:, axis], minlength=self.bin_count) + 1
                prior = (counts / counts.sum()).log()
                self.center_outputs.bias.view(2, 2, self.bin_count)[axis, 0].copy_(prior)

    def bin_targets(self, offsets):
        return ((offsets + self.half_range) / self.bin_width).floor().long().clamp(0, self.bin_count - 1)

    def forward_parts(self, features):
        codes = self.center_outputs(features).reshape(-1, 2, 2, self.bin_count)
        logits = codes[:, :, 0]
        residuals = codes[:, :, 1]
        selected = logits.argmax(-1)
        residual = residuals.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
        xy = self.centers[selected] + self.bin_width * residual
        output = torch.cat((xy, self.other_outputs(features)), dim=1)
        return output, logits, residuals

    def forward(self, features):
        return self.forward_parts(features)[0]

    def center_loss(self, parts, target):
        output, logits, residuals = parts
        bins = self.bin_targets(target[:, :2])
        selected_residuals = residuals.gather(-1, bins.unsqueeze(-1)).squeeze(-1)
        targets = (target[:, :2] - self.centers[bins]) / self.bin_width
        classification = F.cross_entropy(logits.reshape(-1, self.bin_count), bins.reshape(-1))
        regression = F.smooth_l1_loss(selected_residuals, targets, beta=1 / 9)
        vertical = F.smooth_l1_loss(output[:, 2], target[:, 2], beta=1 / 9)
        return (2 * (classification + regression) + vertical) / 3


class QualityBinnedBoxOutput(BinnedBoxOutput):
    """Joint localization output and a learned IoU-guided confidence branch."""

    def __init__(self, direct_head, training_offsets):
        super().__init__(direct_head, training_offsets)
        self.quality = nn.Sequential(
            nn.Linear(direct_head.in_features + direct_head.out_features, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def quality_logit(self, features, output):
        # Confidence learning cannot move box coordinates to manipulate its target.
        return self.quality(torch.cat((features.detach(), output.detach()), dim=1)).squeeze(1)
