import time

import gymnasium as gym
import torch
import multiprocessing as mp
import numpy as np
from functions import ObsNorm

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
        self.states[step] = s
        self.next_states[step] = n
        self.values[step] = v
        self.rewards[step] = r
        self.actions[step] = a
        self.log_probs[step] = l
        self.done[step] = d



class ParallelRollout:
    def __init__(self, n_envs, obs_dim, act_dim, obs_norm=False):
        self.n_envs = n_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_norm = ObsNorm(obs_dim) if obs_norm else False

        self.processes, self.shared, self.start_sems, self.done_sems, self.shutdown = build_processes(n_envs, obs_dim, act_dim)

    def run(self, actor, critic, rollout_steps):
        return run_processes(
            self.shared,
            self.start_sems,
            self.done_sems,
            actor,
            critic,
            rollout_steps,
            self.n_envs,
            self.act_dim,
            self.obs_dim,
            self.obs_norm
        )

    def close(self):
        self.shutdown.value = True

        for sem in self.start_sems:
            sem.release()

        for process in self.processes:
            process.join(timeout=5)

            if process.is_alive():
                process.terminate()
                process.join()


def create_shared_buffers(n_envs, obs_dim, act_dim):
    raw_actions = mp.RawArray('f', n_envs * act_dim)

    raw_obs = mp.RawArray('f', n_envs * obs_dim)
    raw_next_obs = mp.RawArray('f', n_envs * obs_dim)

    raw_rewards = mp.RawArray('f', n_envs)
    raw_dones = mp.RawArray('b', n_envs)

    return (
        raw_actions,
        raw_obs,
        raw_next_obs,
        raw_rewards,
        raw_dones,
    )


def get_shared_views(raw, n_envs, obs_dim, act_dim):
    raw_actions, raw_obs, raw_next_obs, raw_rewards, raw_dones = raw

    return {
        "actions": np.frombuffer(raw_actions, dtype=np.float32)
        .reshape(n_envs, act_dim),

        "obs": np.frombuffer(raw_obs, dtype=np.float32)
        .reshape(n_envs, obs_dim),

        "next_obs": np.frombuffer(raw_next_obs, dtype=np.float32)
        .reshape(n_envs, obs_dim),

        "rewards": np.frombuffer(raw_rewards, dtype=np.float32),

        "dones": np.frombuffer(raw_dones, dtype=np.int8),
    }


def run_parallel_rollout(
        worker_id,
        raw_buffers,
        start_sem,
        done_sem,
        shutdown,
        n_envs,
        obs_dim,
        act_dim,
):
    """

    :param conn: connection object between main process and specific process
    :param num_env: the index of process this is
    :return: None, all information is sent through the connection

    This function will wait simulate the steps for the main process
    at init this subprocess will send the starting state to the main process which will return an action
    to take, this is repeated until we reach the desired rollout steps, in which the main process will return
    a None action, leading this subprocess to halt and close itself

    """

    # NumPy views referencing the shared RawArrays
    shared = get_shared_views(
        raw_buffers, n_envs, obs_dim, act_dim
    )

    env = gym.make("BipedalWalker-v3")
    obs, _ = env.reset(seed=SEED + worker_id)

    # add initial obs to
    shared['obs'][worker_id] = obs
    done_sem.release()

    def define_done(term, trunc):
        if term and trunc:
            done = 2
        elif term and not trunc:
            done = 1
        elif not term and trunc:
            done = -1
        else:
            done = 0
        return done

    try:
        while True:

            start_sem.acquire()

            if shutdown.value:  # the main process has changed the value to True hence stop
                break

            action = shared['actions'][worker_id]

            next_obs, reward, terminated, truncated, _ = env.step(action)


            # -1 truncated, 1 terminated, 0 neither, 2 both
            done = define_done(terminated, truncated)

            if terminated or truncated:  #
                main_next_state, info = env.reset()
            else:
                main_next_state = next_obs

            shared['obs'][worker_id] = main_next_state
            shared['next_obs'][worker_id] = next_obs
            shared['rewards'][worker_id] = reward
            shared['dones'][worker_id] = done

            # tell main results are ready
            done_sem.release()

    finally:
        env.close()


def build_processes(n_envs, obs_dim, act_dim):
    # allocate shared memory
    raw_buffers = create_shared_buffers(n_envs, obs_dim, act_dim)

    # create semaphore
    start_sems = [mp.Semaphore(0) for _ in range(n_envs)]
    done_sems = [mp.Semaphore(0) for _ in range(n_envs)]

    # shutdown flag
    shutdown = mp.Value('b', False)

    processes = []

    for i in range(n_envs):
        process = mp.Process(
            target=run_parallel_rollout,
            args=(i, raw_buffers, start_sems[i], done_sems[i], shutdown, n_envs, obs_dim, act_dim)
        )

        process.start()
        processes.append(process)

    # wait for workers to init their envs
    for sem in done_sems:
        sem.acquire()

    # get shared numpy memory
    shared = get_shared_views(raw_buffers, n_envs, obs_dim, act_dim)

    return processes, shared, start_sems, done_sems, shutdown



def run_processes(shared, start_sems, done_sems, actor, critic, rollout_steps, n_envs, act_dim, obs_dim, obs_norm=False):
    # initialise buffer for trajectory storage
    buffer = GlobalRolloutBuffer(rollout_steps, obs_dim, n_envs, act_dim)

    # Tensor views over shared memory (no copying)
    obs = torch.from_numpy(shared["obs"])
    next_obs = torch.from_numpy(shared["next_obs"])
    rewards = torch.from_numpy(shared["rewards"])
    dones = torch.from_numpy(shared["dones"])
    shared_actions = torch.from_numpy(shared["actions"])

    with torch.inference_mode():

        for t in range(rollout_steps):

            states_t = obs.clone()
            if obs_norm:
                states_t = obs_norm.apply(states_t)

            actions_t, log_probs_t = actor.get_cont_action(states_t)
            values_t = critic.get_value(states_t)

            # save the actions
            shared_actions.copy_(actions_t.clamp(-1, 1))

            # Start all workers
            for sem in start_sems:
                sem.release()

            # Wait until all workers finish
            for sem in done_sems:
                sem.acquire()

            next_states_t = (
                obs_norm.normalise(next_obs)
                if obs_norm is not False
                else next_obs
            )

            # add all the data to the rollout buffer
            buffer.add(
                t,
                states_t,
                next_states_t,
                values_t,
                rewards,
                actions_t,
                log_probs_t,
                dones
            )

    return buffer