
import torch
import math
from typing import Optional, Callable, Iterable

class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9,0.999), weight_decay=0.1, eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr, "betas":betas, "weight_decay":weight_decay, "eps":eps}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            decay = group["weight_decay"]
            eps = group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                m = state.get("fm", torch.zeros(p.shape)).to(p.device)
                v = state.get("sm", torch.zeros(p.shape)).to(p.device)
                t = state.get("t", 1)
                grad = p.grad.data
                p.data -= lr*decay*p.data
                lr = lr * math.sqrt(1-betas[1]**t)/(1-betas[0]**t)
                m = betas[0]*m + (1-betas[0])*grad
                v = betas[1]*v + (1-betas[1])*(grad.square())
                p.data -= lr * m / (torch.sqrt(v) + eps)

                state["fm"] = m
                state["sm"] = v
                state["t"] = t+1
