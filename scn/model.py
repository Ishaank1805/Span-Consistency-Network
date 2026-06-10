# SCN model: span-consistency layer, cross-marker attention, and the full network.

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DebertaV2Model

from .config import MARKERS


class SpanConsistencyLayer(nn.Module):
    def __init__(self, max_span_width=15, gamma=1.0):
        super().__init__()
        self.max_span_width = max_span_width
        self.gamma = nn.Parameter(torch.tensor(gamma))
        self.width_logits = nn.Parameter(torch.zeros(max_span_width))

    def forward(self, token_scores, attention_mask):
        B, N = token_scores.shape

        NEG_INF = -1e4
        masked_scores = token_scores.masked_fill(attention_mask == 0, NEG_INF)
        width_weights = torch.softmax(self.width_logits, dim=0)

        all_boosts = [masked_scores]

        for width in range(2, min(self.max_span_width + 1, N + 1)):
            windows = masked_scores.unfold(1, width, 1)
            span_mins, _ = windows.min(dim=2)

            w_idx = min(width - 2, len(width_weights) - 1)
            weighted_mins = span_mins * width_weights[w_idx]

            shifts = []
            num_spans = span_mins.size(1)

            for offset in range(width):
                left_pad = offset
                right_pad = N - num_spans - offset
                if right_pad >= 0:
                    shifted = F.pad(weighted_mins, (left_pad, right_pad), value=NEG_INF)
                    shifts.append(shifted)

            if shifts:
                stacked = torch.stack(shifts, dim=0)
                expanded = stacked.max(dim=0)[0]
                all_boosts.append(expanded)

        all_boosts_stack = torch.stack(all_boosts, dim=0)
        boost = all_boosts_stack.max(dim=0)[0]

        return token_scores + self.gamma * boost


class CrossMarkerAttention(nn.Module):
    def __init__(self, num_markers, hidden_dim=64):
        super().__init__()
        self.num_markers = num_markers
        self.correlation_matrix = nn.Parameter(torch.eye(num_markers) * 0.5)
        self.cross_mlp = nn.Sequential(
            nn.Linear(num_markers, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_markers)
        )
        self.gate = nn.Parameter(torch.tensor(0.3))

    def forward(self, marker_logits):
        probs = torch.sigmoid(marker_logits)
        correlated = torch.matmul(probs, self.correlation_matrix)
        refined = self.cross_mlp(correlated)
        output = marker_logits + torch.sigmoid(self.gate) * refined
        return output


class SpanConsistencyNetwork(nn.Module):
    def __init__(self, model_name, num_markers, marker_max_widths, gamma=1.0):
        super().__init__()
        self.encoder = DebertaV2Model.from_pretrained(model_name)
        self.hidden_size = self.encoder.config.hidden_size
        self.num_markers = num_markers
        self.marker_max_widths = marker_max_widths

        self.token_scorers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hidden_size, 512),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 1)
            )
            for _ in range(num_markers)
        ])

        self.consistency_layers = nn.ModuleList([
            SpanConsistencyLayer(
                max_span_width=marker_max_widths[MARKERS[m]],
                gamma=gamma
            )
            for m in range(num_markers)
        ])

        self.cross_marker_attn = CrossMarkerAttention(num_markers, hidden_dim=64)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        marker_logits = []
        for m in range(self.num_markers):
            token_scores = self.token_scorers[m](h).squeeze(-1)
            boosted_scores = self.consistency_layers[m](token_scores, attention_mask)
            marker_logits.append(boosted_scores)

        stacked_logits = torch.stack(marker_logits, dim=-1)
        refined_logits = self.cross_marker_attn(stacked_logits)

        return refined_logits
