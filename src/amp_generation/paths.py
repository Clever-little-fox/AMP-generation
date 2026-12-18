"""项目路径与默认数据版本。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/processed/dbaasp_split_v2"
LEGACY_SPLIT_DIR = ROOT / "data/processed/dbaasp_split_v1"
