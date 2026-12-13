"""Cold PyTorch refits. Fixed epochs, no test-based selection."""

import os
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler


def tensor(x):
    return torch.as_tensor(
        x, dtype=torch.float32, device=os.environ.get("DEVICE", "cuda")
    )


def net(p, q, seed):
    torch.manual_seed(int(seed))
    return nn.Sequential(
        nn.Linear(p, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, q),
    ).to(os.environ.get("DEVICE", "cuda"))


def train(model, n, epochs, loss, param=None, bounds=None):
    groups = [dict(params=model.parameters())]
    if param is not None:
        groups.append(dict(params=[param], lr=0.01))
    cuda = next(model.parameters()).is_cuda
    opt = torch.optim.AdamW(groups, lr=0.001, weight_decay=0.0001, fused=cuda)
    for _ in range(epochs):
        for ids in torch.randperm(n, device=next(model.parameters()).device).split(
            1024
        ):
            opt.zero_grad(set_to_none=True)
            loss(ids).backward()
            opt.step()
            if param is not None:
                with torch.no_grad():
                    param.clamp_(*bounds)


def mlp(x, target, tr, va, te, seed, epochs, lam=0.0):
    # va is unused. Kept to accept historical HVAC split plans.
    sx, sy = StandardScaler().fit(x[tr]), StandardScaler().fit(target[tr])
    a, b = tensor(sx.transform(x[tr])), tensor(sy.transform(target[tr]))
    model = net(a.shape[1], b.shape[1], seed)

    def loss(i):
        val = (model(a[i]) - b[i]).square().mean()
        if lam:
            val = val + lam * sum(
                p.square().sum() for p in model.parameters() if p.ndim == 2
            )
        return val

    train(model, len(tr), epochs, loss)
    with torch.no_grad():
        out = model(tensor(sx.transform(x[te]))).cpu().numpy().astype(float)
    return sy.inverse_transform(out)
