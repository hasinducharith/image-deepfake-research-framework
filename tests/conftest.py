from pathlib import Path
import sys

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "image_deepfake_framework"
sys.path.insert(0, str(SOURCE_ROOT))
