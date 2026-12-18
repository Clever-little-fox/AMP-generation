"""模型配置与实例构建。"""
from p1_transformer import TransformerMaskedModel

BEST_MODEL_CONFIG = dict(model_type="transformer", condition_size=13, vocab_size=22,
                         d_model=64, nhead=4, num_layers=2, dim_feedforward=128,
                         dropout=0.2, max_len=64)


def build_any_model(config):
    if dict(config) != BEST_MODEL_CONFIG:
        raise ValueError("Primary workflow supports only the selected 13D small Transformer; other models are in research/")
    values = dict(config)
    values.pop("model_type")
    return TransformerMaskedModel(**values)
