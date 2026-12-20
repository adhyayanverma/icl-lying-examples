"""Small causal transformer for in-context regression.

The prompt is read as the token sequence  x_1, y_1, x_2, y_2, ..., x_k, y_k, x_query.
Each y is placed in the first coordinate of a d-dimensional zero vector. The model makes
one prediction at every x token, using only that token and the ones before it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-LayerNorm transformer block."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, h):
        batch, length, width = h.shape
        qkv = self.qkv(self.norm1(h)).view(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = h + self.out(attended.transpose(1, 2).reshape(batch, length, width))
        return h + self.mlp(self.norm2(h))


class InContextTransformer(nn.Module):
    def __init__(self, d, k, layers=4, width=128, heads=4, max_shift=0):
        """``k`` is the longest prompt, in examples. Shorter prompts work too.

        ``max_shift`` adds position embeddings so that a prompt can start up to that many
        examples late. Shifting prompts at random during training makes every position
        appear early in some prompts, where an extra example matters most.
        """
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} is not divisible by {heads} heads")
        self.embed = nn.Linear(d, width)
        self.max_shift = max_shift
        self.position = nn.Parameter(torch.zeros(2 * (k + max_shift) + 1, width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(width, 1)

        nn.init.normal_(self.position, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)
        # Keep the residual stream's size independent of depth (GPT-2 initialization).
        for block in self.blocks:
            for layer in (block.out, block.mlp[-1]):
                nn.init.normal_(layer.weight, std=0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def interleave(xs, ys):
        """(batch, n+1, d), (batch, n) -> tokens (batch, 2n+1, d)."""
        batch, n_x, d = xs.shape
        tokens = xs.new_zeros(batch, 2 * n_x - 1, d)
        tokens[:, 0::2] = xs
        tokens[:, 1::2, 0] = ys
        return tokens

    def forward(self, xs, ys, shift=None):
        """Predict w . x at every x position: (batch, n+1). The last one is the query.

        ``shift`` (batch,) gives each prompt's starting position in examples; default 0.
        """
        tokens = self.interleave(xs, ys)
        index = torch.arange(tokens.shape[1], device=tokens.device)
        if shift is not None:
            index = 2 * shift.unsqueeze(1) + index
        h = self.embed(tokens) + self.position[index]
        for block in self.blocks:
            h = block(h)
        return self.readout(self.norm(h[:, 0::2])).squeeze(-1)

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())
