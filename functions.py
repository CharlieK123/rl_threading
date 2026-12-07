import torch

class RunningMeanVarArray:
    def __init__(self, size):
        self.running_mean = torch.zeros(size)
        self.running_var = torch.ones(size)
        self.count = 1e-4  # numerical stability

    def update(self, x):
        with torch.no_grad():

            # x = (n_envs, obs_dim)
            batch_mean = x.mean(dim=0)
            batch_var = x.var(dim=0, correction=0)
            batch_count = x.shape[0]  # n_envs

            # adjust mean
            new_count = self.count + batch_count
            new_mu = batch_mean - self.running_mean

            new_mean = self.running_mean + ((batch_count / new_count) * new_mu)

            # adjust var
            new_var = self.count * self.running_var + \
            batch_count * batch_var + \
            ((self.count*batch_count) / new_count) * (new_mu ** 2)

            new_var /= new_count

            self.running_mean = new_mean
            self.running_var = new_var
            self.count = new_count


class ObsNorm:
    def __init__(self, obs_dim):
        self.run_stats = RunningMeanVarArray(obs_dim)
        self.obs_dim = obs_dim

    def apply(self, x):
        self.run_stats.update(x)
        return self.normalise(x)

    def normalise(self, x):
        stats = self.run_stats
        return (x - stats.running_mean) / torch.sqrt(stats.running_var + 1e-8)



class LinearDecay:
    def __init__(self, start, end, steps):
        self.start_val = start
        self.end_val = end
        self.updates = steps

        self.value = start

    def step(self):
        self.value -= (self.start_val - self.end_val) / (self.updates - 1)

def ev(values, returns):
    with torch.inference_mode():
        numer = torch.var((returns - values))
        denom = torch.var(returns) + 1e-8
        return 1 - (numer / denom)