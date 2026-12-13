"""Classifiers compared in the experiments. Input: (B, T, F)."""
import torch
import torch.nn as nn


class ActionMLP(nn.Module):
    """Baseline: flatten the whole window, two hidden layers."""

    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionGRU(nn.Module):
    """Bidirectional GRU over frames; mean + max pooling over time."""

    def __init__(self, n_features, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, num_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values], -1))


class ActionTCN(nn.Module):
    """1D convolutions over time (dilated), global pooling."""

    def __init__(self, n_features, num_classes, hidden=64, dropout=0.3):
        super().__init__()
        layers, c = [], n_features
        for d in (1, 2, 4):
            layers += [nn.Conv1d(c, hidden, 3, padding=d, dilation=d), nn.BatchNorm1d(hidden), nn.ReLU()]
            c = hidden
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, num_classes))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1))


class TwoStage(nn.Module):
    """Exercise classifier + one correct-vs-mistake classifier per exercise.

    groups: class indices of each exercise, e.g. [[0, 1], [2, 3], ...].
    forward() returns log P(class) = log P(exercise) + log P(form | exercise),
    so softmax(forward(x)) is the usual class distribution.
    """

    def __init__(self, base, seq_len, n_features, groups):
        super().__init__()
        self.groups = [list(g) for g in groups]
        self.num_classes = sum(len(g) for g in groups)
        self.exercise = build_model(base, seq_len, n_features, len(groups))
        self.form = nn.ModuleList(build_model(base, seq_len, n_features, len(g)) for g in groups)

    def forward(self, x):
        log_ex = torch.log_softmax(self.exercise(x), 1)
        out = x.new_empty(len(x), self.num_classes)
        for e, g in enumerate(self.groups):
            out[:, g] = log_ex[:, e:e + 1] + torch.log_softmax(self.form[e](x), 1)
        return out


def build_model(name, seq_len, n_features, num_classes, groups=None):
    if groups is not None:
        return TwoStage(name, seq_len, n_features, groups)
    if name == "mlp":
        return ActionMLP(seq_len * n_features, num_classes)
    if name == "gru":
        return ActionGRU(n_features, num_classes)
    if name == "tcn":
        return ActionTCN(n_features, num_classes)
    raise ValueError(name)
