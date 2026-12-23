import torch
from torch import nn


def tower(a, b, c, p):
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Dropout(p),
                         nn.Linear(b, c), nn.ReLU(), nn.Dropout(p))


class Ranker(nn.Module):
    def __init__(self, dropout=0.1):
        super().__init__()
        self.state = tower(96, 64, 32, dropout)
        self.candidate = tower(32, 32, 16, dropout)
        self.head = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, state, candidates, legal):
        shared = self.state(state).unsqueeze(1).expand(-1, candidates.shape[1], -1)
        x = torch.cat((shared, self.candidate(candidates)), dim=-1)
        return self.head(x).squeeze(-1).masked_fill(~legal, -torch.inf)

    score = forward


def marginal_loss(logits, positives, legal, weights):
    positive = positives & legal
    valid = positive.any(-1) & (weights > 0)
    scores = logits[valid]
    all_scores = scores.masked_fill(~legal[valid], -torch.inf)
    good = scores.masked_fill(~positive[valid], -torch.inf)
    losses = torch.logsumexp(all_scores, -1) - torch.logsumexp(good, -1)
    return (weights[valid] * losses).sum() / weights[valid].sum().clamp_min(1e-12)
