import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, shape, variant='improved'):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5)),
            nn.Flatten(), nn.Linear(32*5*5, 128), nn.ReLU())
        if variant == 'dqn':
            self.head = nn.Linear(128, 4)
        else:
            self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
            self.encoded = variant in ('improved', 'no_per')
            self.advantage = nn.Sequential(nn.Linear(130 if self.encoded else 128, 64), nn.ReLU(), nn.Linear(64, 1 if self.encoded else 4))
        self.register_buffer('directions', torch.tensor([[-1., 0.], [1., 0.], [0., -1.], [0., 1.]]))

    def forward(self, state):
        features = self.encoder(state)
        if self.variant == 'dqn':
            return self.head(features)
        if self.encoded:
            state_actions = torch.cat((features[:, None, :].expand(-1, 4, -1), self.directions[None].expand(features.size(0), -1, -1)), dim=-1)
            advantage = self.advantage(state_actions).squeeze(-1)
        else:
            advantage = self.advantage(features)
        return self.value(features) + advantage - advantage.mean(dim=1, keepdim=True)
