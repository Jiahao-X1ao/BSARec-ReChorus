"""BSARec for ReChorus, implemented from the paper's mathematical description.

Reference: Shin et al., AAAI 2024, pp. 8984-8992,
https://arxiv.org/abs/2312.10325 . Author implementation checked at
https://github.com/yehjin-shin/BSARec/tree/c80bdc0f1a889b78fe9a27e2058389cc84caea84
(src/model/bsarec.py and src/model/_modules.py). No author source is vendored.

Details clarified by that reference: rFFT cutoff c//2+1, squared beta,
branch-local residual normalization, D->4D->D FFN and fixed left padding.
This model uses the course's nonempty-prefix data protocol and excludes padding
from CE. It is not an exact reproduction of the author's data/training pipeline.
"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import SequentialModel
from models.sequential._course_ce import FullCatalogCEMixin


def right_to_left_padding(history, lengths, max_length):
    """Move a fixed right-padded history to the author's fixed left padding."""
    if history.ndim != 2 or history.shape[1] != max_length:
        raise ValueError('history_items must have fixed width history_max.')
    if lengths.ndim != 1 or lengths.shape[0] != history.shape[0]:
        raise ValueError('lengths must contain one length per history.')
    if torch.any(lengths < 1) or torch.any(lengths > max_length):
        raise ValueError('BSARec requires 1 <= history length <= history_max.')
    positions = torch.arange(max_length, device=history.device)[None, :]
    source = positions - (max_length - lengths[:, None])
    gathered = history.gather(1, source.clamp(min=0))
    return gathered.masked_fill(source < 0, 0)


class BSALayerNorm(nn.Module):
    """Population-variance normalization used by the reference DSP and FFN."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        centered = x - x.mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + 1e-12) * self.weight + self.bias


class FrequencyLayer(nn.Module):
    def __init__(self, width, c, dropout=0.0, beta_mode='vector'):
        super().__init__()
        self.c = c
        self.cutoff = c // 2 + 1
        self.beta_mode = beta_mode
        if beta_mode in ('vector', 'scalar'):
            self.sqrt_beta = nn.Parameter(torch.randn(1, 1, width if beta_mode == 'vector' else 1))
        elif beta_mode in ('zero', 'one'):
            self.register_buffer('fixed_beta', torch.tensor(float(beta_mode == 'one')))
        else:
            raise ValueError('beta_mode must be vector, scalar, zero or one.')
        self.norm = BSALayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    @property
    def beta(self):
        return self.sqrt_beta.square() if hasattr(self, 'sqrt_beta') else self.fixed_beta

    def decompose(self, x):
        """Split along sequence positions; low + high reconstructs the input."""
        # Float32 FFT supports arbitrary sequence lengths on CUDA; CUDA half
        # precision FFT only supports powers of two (the paper uses length 50).
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        spectrum = torch.fft.rfft(work, dim=1, norm='ortho')
        keep = torch.arange(spectrum.shape[1], device=x.device) < self.cutoff
        low = torch.fft.irfft(spectrum * keep[None, :, None], n=x.shape[1], dim=1, norm='ortho')
        low = low.to(x.dtype)
        return low, x - low

    def forward(self, x):
        low, high = self.decompose(x)
        return self.norm(x + self.dropout(low + self.beta * high))


class BSAAttention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.attention_dropout = nn.Dropout(dropout)
        self.output_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, x, additive_mask):
        batch, length, width = x.shape
        def split(projection):
            return projection(x).reshape(batch, length, self.heads, self.head_width).transpose(1, 2)
        query, key, value = split(self.query), split(self.key), split(self.value)
        weights = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_width)
        weights = self.attention_dropout((weights + additive_mask).softmax(dim=-1))
        context = (weights @ value).transpose(1, 2).contiguous().reshape(batch, length, width)
        return self.norm(x + self.output_dropout(self.output(context)))


class BSABlock(nn.Module):
    def __init__(self, width, heads, dropout, c, alpha, beta_mode, learnable_alpha):
        super().__init__()
        self.frequency = FrequencyLayer(width, c, dropout, beta_mode)
        self.attention = BSAAttention(width, heads, dropout)
        if learnable_alpha:
            if not 0.0 < alpha < 1.0:
                raise ValueError('Learnable alpha must start strictly between zero and one.')
            self.alpha_logit = nn.Parameter(torch.tensor(math.log(alpha / (1.0 - alpha))))
        else:
            self.register_buffer('fixed_alpha', torch.tensor(float(alpha)))
        self.ffn_in = nn.Linear(width, 4 * width)
        self.ffn_out = nn.Linear(4 * width, width)
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_norm = BSALayerNorm(width)

    @property
    def alpha(self):
        return self.alpha_logit.sigmoid() if hasattr(self, 'alpha_logit') else self.fixed_alpha

    def forward(self, x, additive_mask):
        combined = self.alpha * self.frequency(x) + (1.0 - self.alpha) * self.attention(x, additive_mask)
        transformed = self.ffn_out(F.gelu(self.ffn_in(combined), approximate='none'))
        return self.ffn_norm(combined + self.ffn_dropout(transformed))


class BSARec(FullCatalogCEMixin, SequentialModel):
    extra_log_args = ['emb_size', 'num_layers', 'num_heads', 'alpha', 'c', 'beta_mode', 'learnable_alpha']

    @staticmethod
    def parse_model_args(parser):
        parser = SequentialModel.parse_model_args(parser)
        parser.add_argument('--emb_size', type=int, default=64)
        parser.add_argument('--num_layers', type=int, default=2)
        parser.add_argument('--num_heads', type=int, default=1)
        parser.add_argument('--alpha', type=float, default=0.7)
        parser.add_argument('--c', type=int, default=5, help='Paper cutoff; rFFT retains c//2+1 bins.')
        parser.add_argument('--beta_mode', choices=('vector', 'scalar', 'zero', 'one'), default='vector')
        parser.add_argument('--learnable_alpha', type=int, choices=(0, 1), default=0)
        parser.set_defaults(history_max=50, dropout=0.5)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.emb_size, self.num_layers, self.num_heads = args.emb_size, args.num_layers, args.num_heads
        self.alpha, self.c = args.alpha, args.c
        self.beta_mode, self.learnable_alpha = args.beta_mode, args.learnable_alpha
        if self.history_max < 1 or self.num_layers < 1 or self.emb_size < 1 or self.num_heads < 1:
            raise ValueError('History length, embedding size, heads and layers must be positive.')
        if self.emb_size % self.num_heads:
            raise ValueError('emb_size must be divisible by num_heads.')
        if not 0.0 <= self.alpha <= 1.0 or not 1 <= self.c <= self.history_max:
            raise ValueError('Require alpha in [0,1] and c in [1, history_max].')
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size, padding_idx=0)
        self.p_embeddings = nn.Embedding(self.history_max, self.emb_size)
        self.embedding_norm = BSALayerNorm(self.emb_size)
        self.embedding_dropout = nn.Dropout(self.dropout)
        initial_block = BSABlock(self.emb_size, self.num_heads, self.dropout, self.c, self.alpha,
                                 self.beta_mode, self.learnable_alpha)
        # As in the checked reference, layers have independent parameters but
        # initially equal sqrt_beta values. Linear weights are initialized below.
        self.blocks = nn.ModuleList([copy.deepcopy(initial_block) for _ in range(self.num_layers)])
        self.apply(self._init_bsa_weights)

    @staticmethod
    def _init_bsa_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def encode_layers(self, feed_dict):
        """Return embedding and each block's states for mechanism diagnostics."""
        self.check_list = []
        history = right_to_left_padding(feed_dict['history_items'], feed_dict['lengths'], self.history_max)
        positions = torch.arange(self.history_max, device=history.device)
        hidden = self.embedding_dropout(self.embedding_norm(self.i_embeddings(history) + self.p_embeddings(positions)))
        causal = torch.ones((self.history_max, self.history_max), dtype=torch.bool, device=history.device).tril()
        allowed = causal[None, None, :, :] & (history > 0)[:, None, None, :]
        additive_mask = (~allowed).to(hidden.dtype) * -10000.0
        outputs = [hidden]
        for block in self.blocks:
            hidden = block(hidden, additive_mask)
            outputs.append(hidden)
        return outputs

    def encode(self, feed_dict):
        return self.encode_layers(feed_dict)[-1][:, -1, :]
