"""Shared deployment settings for the CLI and API."""
import json
from pathlib import Path

CONFIG = Path(__file__).with_name("config") / "scifact.json"


def rerank_settings(folder, depth=None, batch=None):
    default = {"depth": 25, "batch": 8}
    if folder.name == "scifact" and CONFIG.is_file():
        default = json.loads(CONFIG.read_text(encoding="utf-8"))["selected"]
    return {"depth": default["depth"] if depth is None else depth,
            "batch": default["batch"] if batch is None else batch}
