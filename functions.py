import torch



def ev(values, returns):
    with torch.inference_mode():
        numer = torch.var((returns - values))
        denom = torch.var(returns) + 1e-8
        return 1 - (numer / denom)