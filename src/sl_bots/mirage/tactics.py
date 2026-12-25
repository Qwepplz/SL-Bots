import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def sequences(data):
    starts = [0]
    for i in range(1, len(data["tick"])):
        if (data["seq"][i] != data["seq"][i-1] or data["side"][i] != data["side"][i-1]
                or not 112 <= data["tick"][i]-data["tick"][i-1] <= 144):
            starts.append(i)
    starts.append(len(data["tick"]))
    return [(torch.from_numpy(data["x"][lo:hi]), torch.from_numpy(data["y"][lo:hi]))
            for lo, hi in zip(starts, starts[1:]) if hi > lo]


def padded(rows, device):
    x, y = zip(*rows)
    return (pad_sequence(x, batch_first=True).to(device),
            pad_sequence(y, batch_first=True, padding_value=-1).long().to(device))


class Tactics(nn.Module):
    def __init__(self):
        super().__init__()
        self.team = nn.GRU(36, 16, batch_first=True)
        self.personal = nn.Linear(52, 32)
        self.action = nn.Linear(32, 5)
        self.target = nn.Linear(32, 14)

    def forward(self, x):
        alive = (x[..., 15] > 0).sum(2, keepdim=True).clamp_min(1)
        h, _ = self.team(x.sum(2)/alive)
        combined = torch.cat((x, h.unsqueeze(2).expand(-1, -1, 5, -1)), -1)
        hidden = self.personal(combined).relu()
        action = self.action(hidden)
        legal = torch.cat((torch.ones_like(x[..., :1]), x[..., 32:]), -1)
        return action.masked_fill(legal == 0, -1e4), self.target(hidden)


class Recovery(nn.Module):
    def __init__(self):
        super().__init__()
        self.rank = nn.Linear(8, 1, bias=False)

    def forward(self, x):
        logits = self.rank(x).squeeze(-1).masked_fill(x[..., 0] == 0, -1e4)
        return torch.cat((torch.zeros_like(logits[..., :1]), logits), -1)
