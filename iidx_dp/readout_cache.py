"""Content-addressed provenance cache for DP readout calibrators."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING

from iidx_dp.corpus import Corpus

if TYPE_CHECKING:
    from iidx_dp.dp_model import DPFusionModel
    from iidx_dp.dp_readout import DPReadoutCalibrator

RATE_POLICY: str = "group_span_250ms_v1"
CALIBRATOR_CACHE_SCHEMA_VERSION: int = 2
BOUNDARY_POLICY_VERSION: int = 2
TRANSITION_POLICY_VERSION: int = 2


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dp_calibrator_key(
    *,
    checkpoint_sha256: str,
    corpus_fingerprint: str,
    coord_layer: str,
    center_crops: int,
    seed: int,
) -> str:
    """Return the full content-addressed key for a DP calibrator."""
    payload = {
        "schema_version": CALIBRATOR_CACHE_SCHEMA_VERSION,
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_fingerprint": corpus_fingerprint,
        "coord_layer": coord_layer,
        "center_crops": int(center_crops),
        "seed": int(seed),
        "rate_policy": RATE_POLICY,
        "boundary_policy_version": BOUNDARY_POLICY_VERSION,
        "transition_policy_version": TRANSITION_POLICY_VERSION,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_calibrator_path(
    cache_dir: Path, *, coord_layer: str, calibrator_key: str
) -> Path:
    """Return the default content-addressed calibrator path under `cache_dir`."""
    return Path(cache_dir) / f"calibrator_{coord_layer}_{calibrator_key}.npz"


def _expected_sidecar(
    *,
    calibrator_key: str,
    calibrator_sha256: str,
    checkpoint_sha256: str,
    corpus_fingerprint: str,
    coord_layer: str,
    center_crops: int,
    seed: int,
) -> dict:
    return {
        "calibrator_key": calibrator_key,
        "calibrator_sha256": calibrator_sha256,
        "schema_version": CALIBRATOR_CACHE_SCHEMA_VERSION,
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_fingerprint": corpus_fingerprint,
        "coord_layer": coord_layer,
        "center_crops": int(center_crops),
        "seed": int(seed),
        "rate_policy": RATE_POLICY,
        "boundary_policy_version": BOUNDARY_POLICY_VERSION,
        "transition_policy_version": TRANSITION_POLICY_VERSION,
    }


def load_or_fit_dp_calibrator(
    model: DPFusionModel,
    corpus: Corpus,
    *,
    checkpoint_path: Path,
    cache_path: Path,
    coord_layer: str,
    center_crops: int = 512,
    seed: int = 20261226,
    device: str = "cpu",
) -> DPReadoutCalibrator:
    """Load a provenance-verified calibrator or fit and persist a new one."""
    # Keep torch-dependent DP modules lazy so pure index helpers never import torch.
    from iidx_dp.dp_readout import (
        DPReadoutCalibrator,
        fit_dp_readout_from_corpus,
    )

    checkpoint_path = Path(checkpoint_path)
    cache_path = Path(cache_path)
    ckpt_sha = sha256_file(checkpoint_path)
    expected_key = dp_calibrator_key(
        checkpoint_sha256=ckpt_sha,
        corpus_fingerprint=corpus.fingerprint,
        coord_layer=coord_layer,
        center_crops=center_crops,
        seed=seed,
    )
    sidecar_path = cache_path.with_suffix(".json")

    if cache_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Calibrator provenance mismatch") from exc
        expected = _expected_sidecar(
            calibrator_key=expected_key,
            calibrator_sha256=sha256_file(cache_path),
            checkpoint_sha256=ckpt_sha,
            corpus_fingerprint=corpus.fingerprint,
            coord_layer=coord_layer,
            center_crops=center_crops,
            seed=seed,
        )
        if not isinstance(sidecar, dict) or sidecar != expected:
            raise ValueError("Calibrator provenance mismatch")
        return DPReadoutCalibrator.load(cache_path)

    calibrator = fit_dp_readout_from_corpus(
        model,
        corpus,
        coord_layer=coord_layer,
        center_crops=center_crops,
        seed=seed,
        device=device,
    )
    calibrator.save(cache_path)
    cal_sha = sha256_file(cache_path)
    sidecar_payload = _expected_sidecar(
        calibrator_key=expected_key,
        calibrator_sha256=cal_sha,
        checkpoint_sha256=ckpt_sha,
        corpus_fingerprint=corpus.fingerprint,
        coord_layer=coord_layer,
        center_crops=center_crops,
        seed=seed,
    )
    sidecar_path.write_text(
        json.dumps(sidecar_payload, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return calibrator
