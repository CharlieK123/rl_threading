import torch
import torch.nn as nn
import math
from torch.distributions import Categorical, Normal

class FFN(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_hidden, actor=True, gain=math.sqrt(2)):
        super().__init__()

        layers = []
        self.gain = gain

        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(num_hidden - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        # final layer has no non-linear act
        layers.append(nn.Linear(hidden_dim, out_dim))

        self.network = nn.Sequential(*layers)

        # initialise weights and biases correctly, apply necessary gain
        self.apply(self.init_layer)

        # adjust final layer gain to match recommended actor critic gains
        out_gain = 0.01 if actor else 1
        output_layer = self.network[-1]
        nn.init.orthogonal_(output_layer.weight, gain=out_gain)
        nn.init.zeros_(output_layer.bias)


    def init_layer(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=self.gain)
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x)


class Actor(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_hidden, continuous=True):
        super().__init__()

        self.policy = FFN(in_dim, out_dim, hidden_dim, num_hidden, actor=True)
        if continuous: self.log_std = nn.Parameter(torch.full((out_dim,), -1.0))

    def get_action(self, state):
        logits = self.policy(state)
        dist = Categorical(logits=logits)

        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action, log_prob  # return action tensor and respective log prob

    def get_cont_action(self, state):
        mean = self.policy(state)
        std = self.log_std.clamp(-2, 2).exp().expand_as(mean)
        dist = Normal(mean, std)

        raw_action = dist.rsample()
        squashed = torch.tanh(raw_action)

        log_prob = dist.log_prob(raw_action).sum(-1)
        log_prob -= torch.log(
            1 - squashed.pow(2) + 1e-6
        ).sum(-1)

        return raw_action, log_prob

class Critic(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_hidden):
        super().__init__()

        self.value = FFN(in_dim, out_dim, hidden_dim, num_hidden, actor=False)

    def get_value(self, state):
        return self.value(state).squeeze(-1)  # return predicted value scalar
