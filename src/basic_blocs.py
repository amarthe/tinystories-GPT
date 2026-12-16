import torch
import torch.nn as nn
from einops import rearrange, einsum, reduce
import math
from typing import Optional, Callable, Iterable
import numpy.typing as npt
from src.utils import scaled_dot_product_attention

class Linear(nn.Module):
    
    def __init__(self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        
        super().__init__()
        self.w = nn.Parameter(torch.empty((out_features, in_features), dtype=dtype, device=device))
        std = math.sqrt(2/(in_features + out_features))

        self.w = nn.init.trunc_normal_(self.w, mean=0, std=std, a=-3*std, b=3*std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.w, "... d_in, d_out d_in -> ... d_out")
    
class Embedding(nn.Module):

    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None=None, dtype: torch.dtype | None=None):
        super().__init__()
        self.e = nn.Parameter(torch.empty((num_embeddings, embedding_dim), dtype=dtype, device=device))
        self.e = nn.init.trunc_normal_(self.e, 0,1, -3, 3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.e[token_ids]
    
class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.eps = eps
        self.g = nn.Parameter(torch.ones((d_model,), dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.to(torch.float32)

        rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        x_normalized = x * rms

        return (x_normalized * self.g).to(dtype)
    
class SwiGLU(nn.Module):

    def __init__(self, d_model: int, d_hidden: int | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        if d_hidden is None:
            d_hidden = (int(8 * d_model / 3) // 64)*64 + 64 
        self.w1 = Linear(d_model, d_hidden, device, dtype)
        self.w2 = Linear(d_hidden, d_model, device, dtype)
        self.w3 = Linear(d_model, d_hidden, device, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x3 = self.w3(x)
        product = torch.sigmoid(x1) * x1 * x3
        return self.w2(product)


class RotaryPositionalEmbedding(nn.Module):
    sin: torch.Tensor
    cos: torch.Tensor

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        super().__init__()

        positions = torch.arange(max_seq_len, device=device)

        pair_indices = torch.arange(d_k // 2, device=device)
        inverse_frequencies = theta ** (-2 * pair_indices / d_k)

        grid = positions[:, None] * inverse_frequencies[None, :]

        self.register_buffer("sin", torch.sin(grid), persistent=False)
        self.register_buffer("cos", torch.cos(grid), persistent=False)

    
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        sin = self.sin[token_positions]
        cos = self.cos[token_positions]
        x_e = x[..., 0::2]
        x_o = x[..., 1::2]

        out_e = x_e*cos - x_o*sin
        out_o = x_e*sin + x_o*cos

        out = torch.stack((out_e, out_o), dim=-1)

        return rearrange(out, "... d_pair pair -> ... (d_pair pair)")

class CausalMultiheadSelfAttention(nn.Module):

    def __init__(self, d_model:int , num_heads: int, d_k: int | None = None, d_v: int | None = None, rope: RotaryPositionalEmbedding | None = None, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.num_heads = num_heads

        if d_k is None:
            d_k = d_model // num_heads
        if d_v is None:
            d_v = d_model // num_heads

        self.wq = Linear(num_heads * d_k, d_model, device, dtype)
        self.wk = Linear(num_heads * d_k, d_model, device, dtype)
        self.wv = Linear(num_heads * d_v, d_model, device, dtype)

        self.wo = Linear(d_model, num_heads * d_v, device, dtype)

        self.rope = rope

    def forward(self, x: torch.Tensor, tokens_positions: torch.Tensor | None = None) -> torch.Tensor:

        seq_len = x.shape[-2]

        q = rearrange(self.wq(x), "... seq_len (n_head d_k) -> ... n_head seq_len d_k", n_head = self.num_heads)
        k = rearrange(self.wk(x), "... seq_len (n_head d_k) -> ... n_head seq_len d_k", n_head = self.num_heads)
        v = rearrange(self.wv(x), "... seq_len (n_head d_v) -> ... n_head seq_len d_v", n_head = self.num_heads)

        if self.rope is not None:
            if tokens_positions is None:
                tokens_positions = torch.arange(0,seq_len, dtype=torch.int)

            q = self.rope(q, tokens_positions)
            k = self.rope(k, tokens_positions)

        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device))

        x = scaled_dot_product_attention(q, k, v, mask)
        x = rearrange(x, "... n_heads seq_len d_v -> ... seq_len (n_heads d_v)")
        return self.wo(x)

class TransformerBlock(nn.Module):

    def __init__(self, d_model:int, num_heads:int, d_ff:int, rope: RotaryPositionalEmbedding, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()

        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.mha = CausalMultiheadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

class Transformer(nn.Module):

    def __init__(self,
                 vocab_size: int,
                 context_length: int,
                 d_model: int,
                 num_heads: int,
                 d_ff: int,
                 num_layers: int,
                 rope_theta: float,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None
                 ):

        self.vocab_size = vocab_size
        self.context_length = context_length
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.rope_theta = rope_theta
        self.device = device

        super().__init__()
        self.embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.rope = RotaryPositionalEmbedding(rope_theta, d_model//num_heads, context_length, device)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, self.rope, device, dtype) for i in range(num_layers)])
        self.output_ln = RMSNorm(d_model, device=device, dtype=dtype)
        self.head = Linear(d_model, vocab_size, device=device, dtype=dtype)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.output_ln(x)
        x = self.head(x)

        return x
