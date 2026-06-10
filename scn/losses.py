# Span-Count Regularized Tversky loss (recall-biased): Tversky term + span-count penalty.

import torch
import torch.nn as nn


class SCRTLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, lambda_reg=0.1, smooth=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.lambda_reg = lambda_reg
        self.smooth = smooth

    def forward(self, logits, targets, mask, class_weights):
        probs = torch.sigmoid(logits)
        mask_f = mask.float()

        total_loss = 0.0

        for m in range(probs.shape[-1]):
            p_m = probs[:, :, m] * mask_f
            y_m = targets[:, :, m] * mask_f

            TP = (p_m * y_m).sum()
            FP = (p_m * (1 - y_m)).sum()
            FN = ((1 - p_m) * y_m).sum()

            tversky = (TP + self.smooth) / (
                TP + self.alpha * FP + self.beta * FN + self.smooth
            )
            tversky_loss = 1.0 - tversky

            trans_p = torch.abs(p_m[:, 1:] - p_m[:, :-1])
            trans_mask = mask_f[:, 1:] * mask_f[:, :-1]
            B_pred = (trans_p * trans_mask).sum(dim=1) / 2.0

            y_padded = torch.cat([torch.zeros_like(y_m[:, :1]), y_m], dim=1)
            starts = (y_padded[:, 1:] > y_padded[:, :-1]).float()
            B_gold = (starts * mask_f).sum(dim=1)

            span_loss = ((B_pred - B_gold) ** 2).mean()

            total_loss += class_weights[m] * (tversky_loss + self.lambda_reg * span_loss)

        return total_loss / class_weights.sum()
