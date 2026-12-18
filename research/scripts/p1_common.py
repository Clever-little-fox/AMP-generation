"""模型配置与实例构建。"""
from baseline_models import build_model


def build_any_model(config):
    """按 model_config['model_type'] 构建 GRU/CVAE/Transformer。"""
    config = dict(config)
    if config.get("model_type") == "transformer":
        from p1_transformer import TransformerMaskedModel
        config.pop("model_type")
        return TransformerMaskedModel(**config)
    return build_model(config)
