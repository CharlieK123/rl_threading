import torch
from torch.distributions import Categorical, Normal
import torch.optim as optim
import torch.nn as nn
from functions import *

from model import Actor, Critic

class Data:
    def __init__(self):
        self.total_steps = 0

        self.ppo_loss = []
        self.value_loss = []
        self.ev = []
        self.entropy = []

    def update(self, steps, p_loss, v_loss, ev, ent):
        self.total_steps += steps
        self.ppo_loss.append(p_loss)
        self.value_loss.append(v_loss)
        self.ev.append(ev)
        self.entropy.append(ent)


class PPO:
    def __init__(self,
            obs_dim,
            act_dim,
            hidden_dim,
            num_hidden,
            gamma,
            lmbda,
            eps,
            ent_coef,
            value_coef,
            epochs,
            policy_lr,
            value_lr,
            minibatch,
            discrete=True,
            dynamic_lrs=(False, False),
            kl_target=None):

        self.gamma = gamma
        self.lmbda = lmbda
        self.eps = eps
        self.ent_coef = ent_coef
        self.value_coef = value_coef
        self.epochs = epochs
        self.minibatch = minibatch
        self.discrete = discrete
        self.policy_lr = policy_lr
        self.value_lr = value_lr
        self.kl_target = kl_target

        self.obs_dim = obs_dim
        self.actor = Actor(obs_dim, act_dim, hidden_dim, num_hidden)
        self.critic = Critic(obs_dim, 1, hidden_dim, num_hidden)


        self.policy_optim = optim.Adam(self.actor.parameters(), lr=self.policy_lr, eps=1e-5)
        self.value_optim = optim.Adam(self.critic.parameters(), lr=self.value_lr, eps=1e-5)

        self.data = Data()

    def adjust_coefficients(self, new_p_lr, new_v_lr, new_e_coef):
        for group in self.policy_optim.param_groups:
            group["lr"] = new_p_lr

        for group in self.value_optim.param_groups:
            group["lr"] = new_v_lr

        self.ent_coef = new_e_coef


    def gae(self, buffer):

        with torch.inference_mode():
            next_values = self.critic.get_value(buffer.next_states)

        bootstrap_mask = (buffer.done <= 0)
        TD = buffer.rewards + self.gamma * next_values * bootstrap_mask - buffer.values

        # Advantage At = TD_t + gamma*lambda*At+1
        advantages = torch.zeros_like(buffer.rewards)
        At_1 = 0
        for t in reversed(range(buffer.steps)):
            cont = (buffer.done[t] == 0)
            At = TD[t] + self.gamma * self.lmbda * cont * At_1

            advantages[t] = At
            At_1 = At

        returns = advantages + buffer.values
        return advantages, returns



    def update(self, advantage, returns, buffer):
        rollout_steps, obs_dim, n_envs, act_space = buffer.steps, self.obs_dim, buffer.n_envs, buffer.act_space

        # 0: // Metrics //
        p_loss_sum, v_loss_sum, entropy_sum = 0, 0, 0
        n_batches = 0

        # 1: // Batch Processing //
        states = buffer.states.reshape(rollout_steps * n_envs, obs_dim)
        actions = buffer.actions.reshape(rollout_steps * n_envs, act_space)
        old_log_probs = buffer.log_probs.reshape(rollout_steps * n_envs)
        advantages = advantage.reshape(rollout_steps * n_envs)
        returns = returns.reshape(rollout_steps * n_envs)

        # redundant but maybe needed for tracking
        #values = buffer.values.reshape(rollout_steps * n_envs)
        #rewards = buffer.rewards.reshape(rollout_steps * n_envs)

        # 2: // Minibatching //
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        batch_size = rollout_steps * n_envs

        # 3: // Training Loop //
        for epoch in range(self.epochs):
            indices = torch.randperm(batch_size)

            for start in range(0, batch_size, self.minibatch):
                end = start + self.minibatch
                mb_idx = indices[start:end]

                batch_states = states[mb_idx]
                batch_actions = actions[mb_idx]
                batch_old_log = old_log_probs[mb_idx]
                batch_adv = advantages[mb_idx]
                batch_returns = returns[mb_idx]

                # // New Policy and Value Outputs //
                mean = self.actor.policy(batch_states)
                std = self.actor.log_std.clamp(-2, 2).exp().expand_as(mean)
                dist = Normal(mean, std)

                squashed_actions = torch.tanh(batch_actions)

                new_log = dist.log_prob(batch_actions).sum(-1)
                new_log -= torch.log(
                    1 - squashed_actions.pow(2) + 1e-6
                ).sum(-1)

                entropy = dist.entropy().sum(dim=-1).mean()

                values = self.critic.value(batch_states).squeeze(-1)

                # // Calculate Losses //
                r = torch.exp(new_log - batch_old_log)
                policy_loss = -torch.min(r * batch_adv, torch.clamp(r, 1 - self.eps, 1 + self.eps) * batch_adv).mean()
                value_loss = nn.functional.mse_loss(values, batch_returns)

                total_loss = policy_loss + value_loss * self.value_coef - entropy * self.ent_coef

                # // Backpropagate //
                self.policy_optim.zero_grad()
                self.value_optim.zero_grad()

                total_loss.backward()

                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)

                self.policy_optim.step()
                self.value_optim.step()

                # // Save metrics //
                p_loss_sum += policy_loss.item()
                v_loss_sum += value_loss.item()
                entropy_sum += entropy.item()

                n_batches += 1

        # // Calculate metric averages and save //
        with torch.inference_mode():
            predicted_values = self.critic.get_value(states)
        explained_var = ev(predicted_values, returns)

        self.data.update(
            steps=rollout_steps * n_envs,
            p_loss=p_loss_sum / n_batches,
            v_loss=v_loss_sum / n_batches,
            ent=entropy_sum / n_batches,
            ev=explained_var
        )
