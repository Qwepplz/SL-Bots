import torch
from torch import nn


class Movement(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(32, 48)
        self.context = nn.Linear(48, 32)
        self.plan = nn.Linear(32, 6)
        self.personal = nn.Linear(102, 96)
        self.role = nn.Linear(96, 6)
        self.project = nn.Linear(102, 120)
        self.goal = nn.Linear(120, 57)

    def forward(self, x):
        alive = (x[..., 15:16] > 0).float()
        encoded = self.encode(x).relu()
        pool = (encoded * alive).sum(1) / alive.sum(1).clamp_min(1)
        plan = self.plan(self.context(pool).relu())
        shared = torch.cat((pool, plan.softmax(-1)), -1)
        seats = torch.cat((encoded, shared[:, None].expand(-1, x.size(1), -1)), -1)
        hidden = self.personal(seats).relu()
        role = self.role(hidden)
        query = torch.cat((hidden, role.softmax(-1)), -1)
        return plan, role, self.goal(self.project(query).relu())


def legal_scores(raw, x, eta):
    valid = torch.cat((eta >= 0, x[..., 6:7] == 0), -1)
    return raw.masked_fill(~valid, -1e6)


def constrained_scores(raw, x, eta, onward, plan, role):
    scores = legal_scores(raw, x, eta)
    ids = torch.arange(56, device=x.device)
    a = (ids < 4) | ((ids >= 8) & (ids < 20))
    first = scores[:, :4, :56].argmax(-1)
    needs_a = ((x[:, 4, 0] > 0) & (x[:, 4, 6] > 0)
               & (eta[:, :4] >= 0).any(-1).all(-1)
               & ~a[first].any(-1) & (eta[:, 4, a] >= 0).any(-1))
    scores[:, 4, :56].masked_fill_(needs_a[:, None] & ~a, -1e6)
    to_b = x[..., 3] > 0
    direct = torch.where(to_b, eta[..., 4], eta[..., 0])
    remaining = torch.where(to_b[..., None], onward[1], onward[0])
    far = ((x[..., 0] > 0) & (x[..., 1] > 0) & (direct > 5)
           & (x[..., 17] < .8) & (plan[:, None] == 4) & (role == 4))
    progress = ((remaining >= 0) & (remaining < direct[..., None]-.5)
                & (eta+remaining <= direct[..., None]+2.5))
    scores[..., :56].masked_fill_(far[..., None] & ~progress, -1e6)
    scores[..., 56].masked_fill_(far, -1e6)
    return scores
