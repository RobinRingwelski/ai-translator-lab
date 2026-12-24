"""Which AI do we look at? Set LAB_MODEL to the name of a folder in models/ (or to a full path).

Without it, it is the one we started with, and nothing changes. Everything we
measure on another AI is saved in its own folder, data/<name>, so that two AIs
are never mixed: their pieces of text, layers and parts have different numbers.
"""

import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")  # Windows cannot print every piece otherwise
ROOT = Path(__file__).resolve().parent.parent
DEFAULT = "Qwen2.5-0.5B"
MODEL = ROOT / "models" / (os.environ.get("LAB_MODEL") or DEFAULT)
NAME = MODEL.name
SAVES = ROOT / "data" if NAME == DEFAULT else ROOT / "data" / NAME
if NAME != DEFAULT:
    SAVES.mkdir(parents=True, exist_ok=True)
