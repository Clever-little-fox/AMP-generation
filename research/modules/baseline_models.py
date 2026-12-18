"""GRU 与 CVAE 基线模型。"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from amp_generation.data import MASK_ID, PAD_ID, VOCAB_SIZE


class ConditionalGRU(nn.Module):
    def __init__(self, condition_size=11, embedding_dim=32, hidden_dim=64,
                 condition_dim=16, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, embedding_dim, padding_idx=PAD_ID)
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_size, 32), nn.ReLU(), nn.Linear(32, condition_dim)
        )
        self.gru = nn.GRU(
            embedding_dim + condition_dim, hidden_dim,
            batch_first=True, bidirectional=True,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, VOCAB_SIZE))
        self.register_buffer("special_tokens", torch.arange(VOCAB_SIZE) < 2)

    def forward(self, input_ids, lengths, condition):
        tokens = self.embedding(input_ids)                       # [B,L,E]
        context = self.condition_encoder(condition)             # [B,C]
        context = context.unsqueeze(1).expand(-1, tokens.size(1), -1)
        inputs = torch.cat([tokens, context], dim=-1)            # [B,L,E+C]
        packed = pack_padded_sequence(
            inputs, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.gru(packed)
        encoded, _ = pad_packed_sequence(
            encoded, batch_first=True, total_length=input_ids.size(1)
        )
        logits = self.head(encoded)
        return logits.masked_fill(self.special_tokens, torch.finfo(logits.dtype).min)


class ConditionalVAE(nn.Module):
    """条件先验p(z|masked,c)、后验q(z|original,masked,c)、自回归GRU解码器。

    只对遮盖位置建模；可见位置在推理时直接复制。BOS只用于解码器输入，
    沿用原氨基酸ID和22维输出；固定模板长度，不预测EOS。
    """
    is_cvae = True

    def __init__(self, condition_size=11, embedding_dim=32, hidden_dim=64,
                 condition_dim=16, latent_dim=16, dropout=0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.embedding = nn.Embedding(VOCAB_SIZE + 1, embedding_dim, padding_idx=PAD_ID)
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_size, 32), nn.ReLU(), nn.Linear(32, condition_dim))
        self.mask_encoder = nn.GRU(embedding_dim + condition_dim, hidden_dim,
                                   batch_first=True, bidirectional=True)
        self.target_encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True, bidirectional=True)
        context_dim = 2 * hidden_dim + condition_dim
        self.prior = nn.Linear(context_dim, 2 * latent_dim)
        self.posterior = nn.Linear(context_dim + 2 * hidden_dim, 2 * latent_dim)
        self.initial = nn.Linear(context_dim + latent_dim, hidden_dim)
        self.decoder = nn.GRU(embedding_dim + context_dim + latent_dim, hidden_dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, VOCAB_SIZE))
        self.register_buffer("special_tokens", torch.arange(VOCAB_SIZE) < 2)

    @staticmethod
    def _summary(encoder, embeddings, lengths):
        packed = pack_padded_sequence(embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = encoder(packed)
        return torch.cat([hidden[-2], hidden[-1]], dim=-1)

    @staticmethod
    def _normal(parameters):
        mean, logvar = parameters.chunk(2, dim=-1)
        return mean, logvar.clamp(-10, 6)

    def encode(self, inputs, lengths, condition):
        c = self.condition_encoder(condition)
        tokens = torch.cat([self.embedding(inputs), c[:, None].expand(-1, inputs.size(1), -1)], -1)
        context = torch.cat([self._summary(self.mask_encoder, tokens, lengths), c], -1)
        return context, *self._normal(self.prior(context))

    def decode_teacher(self, targets, context, z):
        # 第t步仅接收BOS或原序列第t-1位，不能把当前目标直接喂给解码器。
        bos = targets.new_full((len(targets), 1), VOCAB_SIZE)
        previous = torch.cat([bos, targets[:, :-1]], dim=1)
        memory = torch.cat([context, z], -1)
        tokens = torch.cat([self.embedding(previous), memory[:, None].expand(-1, targets.size(1), -1)], -1)
        encoded, _ = self.decoder(tokens, torch.tanh(self.initial(memory))[None])
        return self.head(encoded).masked_fill(self.special_tokens, torch.finfo(encoded.dtype).min)

    def forward(self, inputs, lengths, condition, targets, eps=None):
        context, pm, pl = self.encode(inputs, lengths, condition)
        full = self._summary(self.target_encoder, self.embedding(targets), lengths)
        qm, ql = self._normal(self.posterior(torch.cat([context, full], -1)))
        eps = torch.randn_like(qm) if eps is None else eps.to(qm)
        z = qm + (0.5 * ql).exp() * eps
        # KL(q||p)，逐样本、逐潜变量维度；非固定N(0,I)的KL公式。
        kl = (0.5 * (pl - ql + (ql.exp() + (qm - pm).square()) / pl.exp() - 1)).clamp_min(0)
        return self.decode_teacher(targets, context, z), kl

    def _rollout(self, inputs, lengths, context, z, temperature=1., generator=None):
        lengths = lengths.to(inputs.device)
        memory = torch.cat([context, z], -1)
        hidden = torch.tanh(self.initial(memory))[None]
        previous = inputs.new_full((len(inputs),), VOCAB_SIZE)
        output = []
        for i in range(inputs.size(1)):
            tokens = torch.cat([self.embedding(previous), memory], -1)[:, None]
            encoded, hidden = self.decoder(tokens, hidden)
            logits = self.head(encoded[:, 0]).masked_fill(self.special_tokens, torch.finfo(encoded.dtype).min)
            chosen = logits.argmax(-1)
            if generator is not None:
                probabilities = (logits[1:, 2:] / temperature).softmax(-1).cpu()
                chosen[1:] = (torch.multinomial(probabilities, 1, generator=generator)[:, 0] + 2).to(inputs.device)
            previous = torch.where(inputs[:, i] == MASK_ID, chosen, inputs[:, i])
            previous = torch.where(i < lengths, previous, PAD_ID)
            output.append(previous)
        return torch.stack(output, dim=1)

    @torch.no_grad()
    def greedy(self, inputs, lengths, condition):
        # 部署路径完全不接收targets，也不调用target_encoder或posterior。
        context, mean, _ = self.encode(inputs, lengths, condition)
        return self._rollout(inputs, lengths, context, mean)

    @torch.no_grad()
    def latent_teacher_tv(self, inputs, lengths, condition, targets):
        """固定真实前缀，仅扰动先验z后的概率总变差；是诊断量，不是部署准确率。"""
        context, mean, logvar = self.encode(inputs, lengths, condition)
        a = self.decode_teacher(targets, context, mean)[..., 2:].softmax(-1)
        b = self.decode_teacher(targets, context, mean + (0.5 * logvar).exp())[..., 2:].softmax(-1)
        return (a - b).abs().sum(-1) / 2

    @torch.no_grad()
    def sample_completions(self, inputs, lengths, condition, samples, temperature, seed):
        if len(inputs) != 1:
            raise ValueError("逐模板采样接口只接收一个模板")
        context, mean, logvar = self.encode(inputs, lengths, condition)
        count = samples + 1
        generator = torch.Generator(device="cpu").manual_seed(seed)
        z = mean.expand(count, -1).clone()
        noise = torch.randn(samples, self.latent_dim, generator=generator).to(mean)
        z[1:] = mean + (0.5 * logvar).exp() * noise
        return self._rollout(inputs.expand(count, -1), lengths.expand(count),
                             context.expand(count, -1), z, temperature, generator)


def build_model(config):
    config = dict(config)
    kind = config.pop("model_type", "gru")  # 兼容此前没有model_type字段的权重
    if kind not in ("gru", "cvae"):
        raise ValueError(f"未知模型类型：{kind}")
    return (ConditionalVAE if kind == "cvae" else ConditionalGRU)(**config)


def expected_moment_loss(logits, inputs, targets, mask, lengths, scale):
    """逐序列返回 E[(mu_generated²-mu_target²)²] / std_train(mu²)²。

    对温度1、各遮盖位置独立采样的分布计算精确期望，无需实际抽样。
    mu是全序列100度疏水矩；目标残基仅用于损失，不输入网络。
    用前四阶矩求出mu²的均值与方差，保留采样波动而非只约束平均向量。
    这与生成评估中的mu绝对误差不是同一个指标；仍须离散补全评估。
    """
    import math
    from amp_generation.descriptors import AMINO_ACIDS, CONFIG

    # 使用double降低四阶矩相减造成的舍入误差，梯度仍回传到原logits。
    scores = logits[..., 2:].double()
    h = scores.new_tensor([CONFIG["moment_scale"][a] for a in AMINO_ACIDS])
    lookup = torch.cat([h.new_zeros(2), h])
    p = scores.softmax(dim=-1)
    m1, m2, m3, m4 = (p @ torch.stack([h ** k for k in range(1, 5)], dim=-1)).unbind(-1)
    variance = (m2 - m1.square()).clamp_min(0)
    third = m3 - 3 * m1 * m2 + 2 * m1 ** 3
    fourth_cumulant = m4 - 4 * m1 * m3 + 6 * m1.square() * m2 - 3 * m1 ** 4 - 3 * variance.square()
    mean = torch.where(mask, m1, lookup[inputs])
    variance, third, fourth_cumulant = [v * mask for v in (variance, third, fourth_cumulant)]
    angle = torch.arange(inputs.size(1), dtype=scores.dtype, device=scores.device)
    angle = angle * math.radians(CONFIG["moment_angle_degrees"])
    c, s = angle.cos(), angle.sin()
    unit_norm = c.square() + s.square()
    mx, my = (mean * c).sum(-1), (mean * s).sum(-1)
    cxx, cyy = (variance * c.square()).sum(-1), (variance * s.square()).sum(-1)
    cxy = (variance * c * s).sum(-1)
    tx, ty = (third * c * unit_norm).sum(-1), (third * s * unit_norm).sum(-1)

    mean_q = mx.square() + my.square() + cxx + cyy
    var_q = (4 * (mx.square() * cxx + 2 * mx * my * cxy + my.square() * cyy)
             + 4 * (mx * tx + my * ty)
             + 2 * (cxx.square() + cyy.square() + 2 * cxy.square())
             + (fourth_cumulant * unit_norm.square()).sum(-1)).clamp_min(0)
    target_h = lookup[targets]
    target_q = (target_h * c).sum(-1).square() + (target_h * s).sum(-1).square()
    n2 = lengths.to(device=scores.device, dtype=scores.dtype).square()
    return (((mean_q - target_q) / n2).square() + var_q / n2.square()) / (scale ** 2)
