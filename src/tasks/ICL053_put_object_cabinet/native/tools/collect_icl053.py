"""Native ICL053 X5 entry, invoked by the standard collection manifest."""

from pathlib import Path
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src/collection_pipeline").is_dir())
sys.path.insert(0, str(ROOT / "src"))

from tasks.ICL053_put_object_cabinet.native.common.environment import cli
from tasks.ICL053_put_object_cabinet.native.tools.icl053_expert import (
    CleanPutObjectCabinet,
    HardPutObjectCabinet,
)

if __name__ == "__main__":
    raise SystemExit(cli(CleanPutObjectCabinet, HardPutObjectCabinet))
