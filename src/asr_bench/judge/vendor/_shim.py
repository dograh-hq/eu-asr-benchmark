"""Minimal stand-ins for the two stt_benchmark modules the vendored judge imports.

Only `get_config().anthropic_api_key` and `Database(db_path=...)` are used by
SemanticWEREvaluator.evaluate*; storage is ours, so Database is inert.
"""
import os
from types import SimpleNamespace


def get_config():
    return SimpleNamespace(anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"))


class Database:
    def __init__(self, db_path=None):
        self.db_path = db_path
