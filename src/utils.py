import torch
import torch.nn as nn
from einops import rearrange, einsum, reduce
import math
from typing import Optional, Callable, Iterable
import numpy.typing as npt

def softmax(x: torch.Tensor, dim:int, temperature:float = 1):
    x = x/temperature
    x -= torch.max(x, dim=dim, keepdim=True).values
    x = x.exp()
    return x / torch.sum(x, dim=dim, keepdim=True)

def scaled_dot_product_attention(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    d_k = queries.shape[-1]

    scores = einsum(queries, keys, "... query d_k, ... key d_k -> ... query key")/math.sqrt(d_k)

    if attention_mask is not None:
        scores -= torch.where(attention_mask, 0., math.inf)

    attention_weights = softmax(scores, dim=-1)
    return einsum(attention_weights, values, "... query key, ... key d_v -> ... query d_v")


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    score = inputs.gather(dim=-1, index=targets.unsqueeze(-1))  
    max_logit = torch.max(inputs, dim=-1, keepdim=True).values
    translated_inputs = inputs - max_logit
    renorm = torch.log(torch.sum(translated_inputs.exp(), dim=-1, keepdim=True))
    return torch.mean(- score + renorm + max_logit)

def cosine_schedule(t: int, lr_max: float, lr_min: float, t_warmup: int, t_cosine:int) -> float:
    if t < t_warmup:
        return lr_max*(t+1)/t_warmup
    elif t <= t_cosine:
        freq = (t - t_warmup)/(t_cosine - t_warmup)
        return lr_min + (1 + math.cos(freq*math.pi))*(lr_max - lr_min)/2
    else:
        return lr_min

def gradient_clipping(params: Iterable[nn.Parameter], max_l2: float, eps: float = 1e-6):
    norm = torch.tensor(0.)
    for param in params:
        if param.grad is None:
            continue
        norm += param.grad.square().sum()
    norm = norm.sqrt()

    if norm < max_l2:
        return
    else:
        for param in params:
            if param.grad is not None:
                param.grad = param.grad * max_l2 / (norm + eps)
        return

def get_batch(x: npt.NDArray, batch_size:int, context_length:int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    l = len(x)
    assert(l > batch_size + context_length)
        
    starts = torch.randint(0, l-context_length, (batch_size,))
    offsets = torch.arange(context_length)

    idxs = starts[:,None] + offsets[None,:]
    
    return torch.tensor(x[idxs], device=device, dtype=torch.int), torch.tensor(x[idxs + 1], device=device, dtype=torch.int)

def save_checkpoint(model, optimizer, iteration, out):
    states = {}
    states["model"]= model.state_dict()
    states["optimizer"]= optimizer.state_dict()
    states["iteration"]= iteration
    torch.save(states, out)

def load_checkpoint(src, model, optimizer):
    states = torch.load(src)
    model.load_state_dict(states["model"])
    optimizer.load_state_dict(states["optimizer"])
    return states["iteration"]

def load_model(src, model):
    states = torch.load(src)
    model.load_state_dict(states["model"])
    return model