"""The common manifest every dataset is converted into.

Metrics and adapters only ever see `Sample`. The dataset hash covers everything
that can change a score: audio bytes, references, alternatives, entities,
segments, review state and the import parameters (padding, VAD) [D26].
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .audio import sha256_file

CONDITIONS = ("native", "tel8k")


class Entity(BaseModel):
    type: str
    text: str
    start_word: int
    end_word: int


class Segment(BaseModel):
    text: str
    lang: str
    start_word: int
    end_word: int


class VadInfo(BaseModel):
    """Offline VAD labelling of one audio condition [D12]."""
    stop_secs: float
    segments: list[tuple[float, float]]   # (start_s, stop_event_s) per speech segment
    final_stop_s: float | None            # audio offset where the final stop event fires


class Sample(BaseModel):
    id: str
    audio: dict[str, str]                 # condition -> path relative to dataset dir
    sample_rate: dict[str, int]           # condition -> rate of that file
    original_sample_rate: int
    duration_s: float                     # unpadded speech-file duration
    pad_s: float
    reference: str
    reference_alternatives: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["en"])
    segments: list[Segment] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    reviewed: bool = False
    vad: dict[str, VadInfo] = Field(default_factory=dict)   # condition -> labels
    metadata: dict = Field(default_factory=dict)

    @property
    def lang(self) -> str:
        """Primary language; code-switched samples list more in `languages`."""
        return self.languages[0] if self.languages else "en"

    @property
    def split(self) -> Literal["public", "private"]:
        return self.metadata.get("split", "public")


def write_manifest(path: Path, samples: list[Sample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(s.model_dump_json() + "\n")


def read_manifest(path: Path) -> list[Sample]:
    with open(path, encoding="utf-8") as f:
        return [Sample.model_validate_json(line) for line in f if line.strip()]


def dataset_hash(dataset_dir: Path, samples: list[Sample], import_params: dict) -> str:
    """Hash of everything that can change a score, independent of row order."""
    h = hashlib.sha256()
    h.update(json.dumps(import_params, sort_keys=True).encode())
    for s in sorted(samples, key=lambda x: x.id):
        record = s.model_dump(exclude={"audio"})
        h.update(json.dumps(record, sort_keys=True).encode())
        for cond in sorted(s.audio):
            h.update(cond.encode())
            h.update(sha256_file(dataset_dir / s.audio[cond]).encode())
    return h.hexdigest()
