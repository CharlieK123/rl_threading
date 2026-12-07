import math

import gymnasium as gym
from model import FFN
import torch
import torch.nn as nn
import multiprocessing as mp
from improved_multi_envs import ParallelRollout
from ppo_implimentation import PPO
import time
from functions import *

class EpisodeTracker:
    def __init__(self, n_envs, alpha=0.02):
        self.episode_rewards = torch.zeros(n_envs)
        self.ema = None
        self.alpha = alpha
        self.completed_episodes = 0

    def ema_from_buffer(self, buffer):
        for t in range(buffer.steps):
            self.episode_rewards += buffer.rewards[t]

            for j in range(buffer.n_envs):
                if buffer.done[t, j] != 0:
                    episode_return = self.episode_rewards[j].item()

                    if self.ema is None:
                        self.ema = episode_return
                    else:
                        self.ema = (
                                (1 - self.alpha) * self.ema
                                + self.alpha * episode_return
                        )

                    self.completed_episodes += 1
                    self.episode_rewards[j] = 0


# // ENV PARAMS //
SEED = 67

UPDATES = 1000
ROLLOUT_STEPS = 500
N_ENVS = 8

OBS_DIM = 24
ACTION_DIM = 4

# // MODEL PARAMS //
HIDDEN_DIM = 128
HIDDEN_LAYERS = 2

# // PPO PARAMS
GAMMA = 0.99
LMBDA = 0.95
EPSILON = 0.2
VALUE_COEF = 0.5
PPO_EPOCHS = 5
POLICY_LR = (1e-4, 1e-4)
VALUE_LR = (1e-4, 1e-4)
ENTROPY_COEF = (0.01, 0.001)
MINIBATCH = 64


if __name__ == '__main__':
    torch.set_num_threads(1)

    policy_lr = LinearDecay(*POLICY_LR, UPDATES)
    value_lr = LinearDecay(*VALUE_LR, UPDATES)
    ent_coef = LinearDecay(*ENTROPY_COEF, UPDATES)

    agent = PPO(
        obs_dim=OBS_DIM,
        act_dim=ACTION_DIM,
        hidden_dim=HIDDEN_DIM,
        num_hidden=HIDDEN_LAYERS,
        gamma=GAMMA,
        lmbda=LMBDA,
        eps=EPSILON,
        ent_coef=ent_coef.value,
        value_coef=VALUE_COEF,
        epochs=PPO_EPOCHS,
        policy_lr=policy_lr.value,
        value_lr=value_lr.value,
        minibatch=MINIBATCH,
        discrete=False,
    )

    start, i = time.time(), 0
    tracker = EpisodeTracker(N_ENVS, alpha=0.02)

    mp.freeze_support()

    rollout = ParallelRollout(N_ENVS, OBS_DIM, ACTION_DIM, obs_norm=True)

    try:
        i = 0

        while i < UPDATES:
            start_time = time.perf_counter()

            buffer = rollout.run(
                agent.actor,
                agent.critic,
                ROLLOUT_STEPS,
            )

            #tracker.episode_rewards.zero_()
            tracker.ema_from_buffer(buffer)

            advantage, returns = agent.gae(buffer)
            agent.update(advantage, returns, buffer)

            policy_lr.step()
            value_lr.step()
            ent_coef.step()
            agent.adjust_coefficients(policy_lr.value, value_lr.value, ent_coef.value)

            elapsed_time = time.perf_counter() - start_time

            if i % 10 == 0:
                print(f"// Update {i}, Timesteps Completed: {agent.data.total_steps} //")
                print(f"EMA: {tracker.ema}, policy loss: {agent.data.ppo_loss[-1]}, value loss: {agent.data.value_loss[-1]}")
                print(f"Explained Var: {agent.data.ev[-1]}, Entropy: {agent.data.entropy[-1]}")
                print(f'Agent std vector: {agent.actor.log_std.detach().clamp(-2, 2).exp().detach()}')
                print(f"Steps Per Second: {(ROLLOUT_STEPS * N_ENVS) / elapsed_time}\n")

            i += 1

    finally:
        rollout.close()






