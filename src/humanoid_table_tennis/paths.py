"""项目共享路径定义。"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
OBJECTS_DIR = MODELS_DIR / "objects"
SCENE_PATH = MODELS_DIR / "scenes" / "table_tennis.xml"
TABLE_MODEL_PATH = OBJECTS_DIR / "table_tennis_table.xml"
BALL_MODEL_PATH = OBJECTS_DIR / "table_tennis_ball.xml"
G1_DIR = OBJECTS_DIR / "unitree_g1"
G1_MODEL_PATH = G1_DIR / "g1_with_racket.xml"
G1_ASSETS_DIR = G1_DIR / "assets"
G1_MANIFEST_PATH = G1_DIR / "assets.sha256"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
