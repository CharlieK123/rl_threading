import time

import gymnasium as gym
import torch
import multiprocessing as mp
import numpy as np

SEED = 67


class GlobalRolloutBuffer:
    def __init__(self, steps, obs_dim, n_envs, act_space):
        self.states = torch.zeros((steps, n_envs, obs_dim), dtype=torch.float32)
        self.next_states = torch.zeros((steps, n_envs, obs_dim), dtype=torch.float32)
        self.values = torch.zeros((steps, n_envs), dtype=torch.float32)

        self.rewards = torch.zeros((steps, n_envs), dtype=torch.float32)
        self.actions = torch.zeros((steps, n_envs, act_space), dtype=torch.float32)
        self.log_probs = torch.zeros((steps, n_envs), dtype=torch.float32)

        self.done = torch.zeros((steps, n_envs), dtype=torch.int8)  # -1 truncated, 1 terminated, 0 neither, 2 both

        self.steps = steps
        self.dim = obs_dim
        self.n_envs = n_envs
        self.act_space = act_space

    def add(self, step, s, n, v, r, a, l, d):
        self.states[step]= s
        self.next_states[step] = n
        self.values[step]= v
        self.rewards[step]= r
        self.actions[step] = a
        self.log_probs[step] = l
        self.done[step] = d

