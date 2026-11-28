"""Dataset import: any source -> manifest + decoded audio conditions + VAD labels.

    source rows ──► decode ──► native (orig rate, 16k if higher) ──► pad ──► wav
                          └──► tel8k  (8 kHz, anti-aliased)      ──► pad ──► wav
                          └──► phone-network conditions (conditions.py), if listed
                                         each condition ──► offline VAD label [D12]
    manifest.jsonl + dataset.json (hash, import params)

Multilingual sources: `hf.files` entries may be dicts
    {path: data/fleurs/de_test.parquet, lang: de, prefix: fleurs-de-, sample: {n: 150, seed: 7}}
`lang` sets each sample's language; `prefix` keeps ids unique across files;
`sample` picks n rows stratified by duration (sorted, cut into n equal strata,
one seeded pick per stratum), reading only the duration/text columns first;
`max_duration_s` drops long clips, `unique_text: true` keeps the first recording
of each sentence (FLEURS has several speakers per sentence).
Plain string entries behave exactly as before (English datasets hash the same).
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
import yaml

from ..pipeline import vad as vadmod
from . import audio as A
from .manifest import Sample, VadInfo, dataset_hash, write_manifest
from . import conditions as COND

IMPORTER_VERSION = "1"


@dataclass
class RawRow:
    id: str
    audio: bytes
    reference: str
    metadata: dict
    lang: str = "en"


class DatasetConfig(dict):
    @classmethod
    def load(cls, path: Path) -> "DatasetConfig":
        return cls(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def stratified_pick(durations: list[float], n: int, seed: int) -> set[int]:
    """n row indices spread across the duration distribution, reproducibly."""
    import random
    order = sorted(range(len(durations)), key=lambda i: (durations[i], i))
    if n >= len(order):
        return set(order)
    rng = random.Random(seed)
    picks = set()
    for k in range(n):
        lo, hi = k * len(order) // n, (k + 1) * len(order) // n
        picks.add(order[rng.randrange(lo, hi)])
    return picks


def iter_hf_parquet(cfg: dict, cache: Path) -> Iterator[RawRow]:
    """Download the dataset's parquet shards via the HF hub and map fields.

    A file spec may override `repo`, `revision` and `fields` (merged over the
    dataset-level ones), so one dataset can mix sources with different schemas.
    `duration_from_samples: <rate>` derives seconds from a sample-count field
    (fields.duration) for sources that store samples instead of seconds.
    """
    from urllib.request import urlretrieve
    cache.mkdir(parents=True, exist_ok=True)
    for spec in cfg["hf"]["files"]:
        legacy = isinstance(spec, str)
        spec = {"path": spec} if legacy else spec
        fields = {**cfg["fields"], **spec.get("fields", {})}
        repo = spec.get("repo", cfg["hf"]["repo"])
        rev = spec.get("revision", cfg["hf"].get("revision", "main"))
        shard = spec["path"]
        local = cache / (Path(shard).name if legacy else
                         (shard if "repo" not in spec else f"{repo}/{shard}").replace("/", "__"))
        if not local.exists():
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{shard}"
            urlretrieve(url, str(local) + ".part")
            Path(str(local) + ".part").replace(local)
        lang = spec.get("lang", cfg.get("lang", "en"))
        prefix = spec.get("prefix", "")
        dur_f = fields.get("duration", "")
        per_s = float(spec.get("duration_from_samples", 1))
        pick = None
        smp = spec.get("sample") or cfg.get("sample")
        if smp:
            cols = pq.read_table(local, columns=[dur_f, fields["reference"]]).to_pydict()
            durs = [(d / per_s if t and t.strip() else 1e9) for d, t in zip(cols[dur_f], cols[fields["reference"]])]
            cap = float(smp.get("max_duration_s", 1e8))
            pool = [i for i, d in enumerate(durs) if d <= cap]
            if smp.get("unique_text"):         # FLEURS: several speakers read each sentence
                seen, uniq = set(), []
                for i in pool:
                    t = cols[fields["reference"]][i]
                    if t not in seen:
                        seen.add(t)
                        uniq.append(i)
                pool = uniq
            sub = stratified_pick([durs[i] for i in pool], int(smp["n"]), int(smp.get("seed", 7)))
            pick = {pool[i] for i in sub}
        pf = pq.ParquetFile(local)
        idx = 0
        for batch in pf.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                i, idx = idx, idx + 1
                if pick is not None and i not in pick:
                    continue
                aud = row[fields["audio"]]
                rid = str(row[fields["id"]])
                if not legacy:
                    rid = prefix + Path(rid).stem
                d = row.get(dur_f, None)
                yield RawRow(id=rid, audio=aud["bytes"], reference=row[fields["reference"]] or "",
                             metadata={"source_duration_s": d / per_s if d is not None else None,
                                       **({"source_file": shard} if not legacy else {})},
                             lang=lang)


def iter_local(cfg: dict, root: Path) -> Iterator[RawRow]:
    """Local folder: `<root>/<manifest>` JSONL with id, audio (path), reference."""
    with open(root / cfg["local"]["manifest"], encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                yield RawRow(r["id"], (root / r["audio"]).read_bytes(), r.get("reference", ""),
                             {k: v for k, v in r.items() if k not in ("id", "audio", "reference")},
                             lang=r.get("lang", cfg.get("lang", "en")))


def import_dataset(cfg: dict, out_dir: Path, limit: int | None = None,
                   rows: Iterator[RawRow] | None = None) -> dict:
    stop_secs = float(cfg.get("stop_secs", vadmod.DEFAULT_STOP_SECS))
    pad_s = round(stop_secs + float(cfg.get("extra_pad_s", 0.5)), 4)
    cond_names = list(cfg.get("conditions", ["native", "tel8k"]))
    cond_params = {"native": "orig (capped at 16k)", "tel8k": 8000}
    cond_params = {c: cond_params[c] if c in cond_params else COND.VERSIONS[c] for c in cond_names}
    if set(cond_names) & COND.NEEDS_FFMPEG:
        COND.ffmpeg_path()                     # fail before downloading anything
    params = {"importer": IMPORTER_VERSION, "stop_secs": stop_secs, "pad_s": pad_s,
              "conditions": cond_params,
              "resampler": "soxr-VHQ", "vad": "pipecat-silero", "limit": limit}
    lv = cfg.get("level")                      # {rms_dbfs, peak_dbfs}; absent = audio unchanged
    if lv:
        lv = {"rms_dbfs": float(lv["rms_dbfs"]), "peak_dbfs": float(lv["peak_dbfs"])}
        params["level"] = lv                   # only when set, so old dataset hashes stay the same
    if rows is None:
        if cfg["source"] == "hf_parquet":
            rows = iter_hf_parquet(cfg, out_dir / "_cache")
        else:
            rows = iter_local(cfg, Path(cfg["local"]["root"]))
    samples: list[Sample] = []
    skipped = []
    for i, r in enumerate(rows):
        if limit is not None and i >= limit:
            break
        x, sr = A.decode(r.audio)
        if lv:                                 # before every condition, so the phone chain
            x, gain_db = A.level(x, **lv)      # sees the same levelled source
            r.metadata = {**r.metadata, "level_gain_db": gain_db}
        native_sr = min(sr, 16000)
        conds = {}
        for c in cond_names:
            if c == "native":
                conds[c] = (A.resample(x, sr, native_sr), native_sr)
            elif c == "tel8k":
                conds[c] = (A.resample(x, sr, 8000), 8000)
            else:
                conds[c] = COND.apply(c, x, sr)
        audio_paths, rates, vads = {}, {}, {}
        for c, (y, csr) in conds.items():
            padded = A.pad_silence(y, csr, pad_s)
            rel = f"audio/{c}/{r.id}.wav"
            A.write_wav(out_dir / rel, padded, csr)
            pcm, _ = A.read_pcm16(out_dir / rel)
            audio_paths[c], rates[c] = rel, csr
            vads[c] = VadInfo(**{k: v for k, v in vadmod.label(pcm, csr, stop_secs).items()
                                 if k in ("stop_secs", "segments", "final_stop_s")})
        meta = {"split": cfg.get("split", "public"), "source": cfg.get("name"),
                "reference_origin": cfg.get("reference_origin", "unknown"), **r.metadata}
        s = Sample(id=r.id, audio=audio_paths, sample_rate=rates, original_sample_rate=sr,
                   duration_s=round(len(x) / sr, 4), pad_s=pad_s, reference=r.reference,
                   languages=[r.lang],
                   reviewed=bool(cfg.get("reviewed", False)), vad=vads, metadata=meta)
        if any(v.final_stop_s is None for v in vads.values()):
            skipped.append(r.id)   # no speech or still speaking at the end: unusable for latency
            s.metadata["latency_unusable"] = True
        samples.append(s)
    write_manifest(out_dir / "manifest.jsonl", samples)
    h = dataset_hash(out_dir, samples, params)
    info = {"name": cfg.get("name"), "hash": h, "n": len(samples), "params": params,
            "latency_unusable": skipped,
            "multi_segment": [s.id for s in samples
                              if len(s.vad[cond_names[0]].segments) > 1],
            "languages": {l: sum(1 for s in samples if s.lang == l)
                          for l in sorted({s.lang for s in samples})}}
    (out_dir / "dataset.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info
