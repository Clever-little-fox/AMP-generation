"""带 FiLM 条件调制的 Transformer。"""
import torch
from torch import nn

from amp_generation.data import PAD_ID, VOCAB_SIZE


class TransformerMaskedModel(nn.Module):
    """遮盖序列 + 描述符 -> 每个位置的氨基酸 logits。

    - 学习式绝对位置编码（最长 max_len）；
    - 条件向量先加到 token 表示，再在每层后用 FiLM 做 scale/shift；
    - FiLM 最后一层零初始化，训练开始时等价于恒等变换。
    """

    def __init__(self, condition_size=11, vocab_size=VOCAB_SIZE, d_model=128,
                 nhead=4, num_layers=4, dim_feedforward=256, dropout=0.15,
                 max_len=64):
        super().__init__()
        if d_model % nhead:
            raise ValueError("d_model 必须能被 nhead 整除")
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.position = nn.Embedding(max_len, d_model)
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_size, d_model), nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.input_norm = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.films = nn.ModuleList([nn.Linear(d_model, 2 * d_model)
                                    for _ in range(num_layers)])
        for film in self.films:
            nn.init.zeros_(film.weight)
            nn.init.zeros_(film.bias)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)
        self.register_buffer("special_tokens", torch.arange(vocab_size) < 2)

    def forward(self, input_ids, lengths=None, condition=None):
        batch, length = input_ids.shape
        if length > self.max_len:
            raise ValueError(f"序列长度 {length} 超过 max_len={self.max_len}")
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        hidden = self.embedding(input_ids) + self.position(positions)
        context = self.condition_encoder(condition) if condition is not None else None
        if context is not None:
            hidden = hidden + context.unsqueeze(1)
        hidden = self.input_norm(hidden)
        padding = input_ids.eq(PAD_ID)
        for layer, film in zip(self.layers, self.films):
            hidden = layer(hidden, src_key_padding_mask=padding)
            if context is not None:
                gamma, beta = film(context).chunk(2, dim=-1)
                hidden = hidden * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        logits = self.head(self.final_norm(hidden))
        return logits.masked_fill(self.special_tokens,
                                  torch.finfo(logits.dtype).min)
