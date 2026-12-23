"""Canonical read-only corpus loader and pure chart-event helpers.

See docs/DATA_CONTRACT.md for the schema_version=1 on-disk format, bitmask
layout, coordinate conventions, and sealed test-split invariants.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
RAW_DP_LANES = 16
HAND_LANES = 8

# Raw DP lane column order: 0=P1 scratch, 1-7=P1 keys, 8-14=P2 keys, 15=P2 scratch.
# Canonical hand order: 0=scratch, 1=nearest key .. 7=farthest key (2P mirrored).
HAND_COLUMNS: dict[int, np.ndarray] = {
    0: np.arange(8, dtype=np.int64),
    1: np.arange(15, 7, -1, dtype=np.int64),
}

# Lane uint8 bitmask.
TAP = np.uint8(0x01)
HOLD_START = np.uint8(0x02)
HOLD_END = np.uint8(0x04)
HOLD_ACTIVE = np.uint8(0x08)
HOLD_BITS = np.uint8(0x0E)       # START | END | ACTIVE
HOLD_KIND_MASK = np.uint8(0x30)  # bits 4-5
HOLD_KIND_SHIFT = 4
RESERVED_MASK = np.uint8(0xC0)   # bits 6-7 must be 0
HOLD_KINDS: tuple[str, ...] = ("CN", "HCN", "BSS", "MSS")

SPLITS: tuple[str, ...] = ("train", "val", "test")
SplitName = Literal["train", "val", "test"]

REQUIRED_EVENT_ARRAYS: tuple[str, ...] = (
    "offsets",
    "lanes",
    "times_ms",
    "beats",
    "bpm_offsets",
    "bpm_beats",
    "bpm_values",
)

REQUIRED_TABLE_COLUMNS: tuple[str, ...] = (
    "chart_id",
    "song_group_id",
    "source",
    "source_uri",
    "split",
    "title",
    "diftype",
    "level",
    "delta_level",
    "dbr_level",
    "bpm_min",
    "bpm_max",
    "total_ms",
    "duration_ms",
    "n_events",
    "has_holds",
    "has_stops",
    "has_mines",
    "has_random",
    "gauge_total",
    "iidx_rating_ec",
    "iidx_rating_hc",
    "iidx_rating_exh",
    "iidx_rating_stat",
    "iidx_count_fc",
    "iidx_count_exh",
    "iidx_count_hc",
    "iidx_count_ec",
    "iidx_count_aaa",
    "iidx_count_aa",
    "iidx_count_a",
    "iidx_analytics_count_ec",
    "iidx_analytics_count_hc",
    "iidx_analytics_count_exh",
    "iidx_max_score_pct",
    "iidx_max_clear_label",
    "iidx_max_clear_code",
    "zasa_rating",
    "bms_rating_ec",
    "bms_rating_hc",
    "bms_count_ec",
    "bms_count_hc",
    "bms_rate_ec_pct",
    "bms_rate_hc_pct",
    "label_match_method",
    "label_match_score",
    "ereter_url",
)

STRING_COLUMNS: tuple[str, ...] = (
    "chart_id",
    "song_group_id",
    "source",
    "source_uri",
    "split",
    "title",
    "diftype",
    "iidx_max_clear_label",
    "label_match_method",
    "ereter_url",
)


class SealedSplitError(PermissionError):
    """Raised when accessing test-split data without allow_test=True."""


@dataclass(frozen=True)
class HoldSpan:
    """One hold span in a single lane (raw 0-15 or canonical hand 0-7)."""

    col: int
    start_idx: int
    end_idx: int
    start_ms: float
    end_ms: float
    start_beat: float
    end_beat: float
    kind: str


@dataclass(frozen=True)
class ChartEvents:
    """Read-only event representation of one chart or crop in raw DP coords.

    Shapes:
      lanes:           (T, 16) uint8
      times_ms:        (T,) float64, nondecreasing, milliseconds from chart start
      beats:           (T,) float64, nondecreasing, beats from chart start
      bpm_beats:       (B,) float64, strictly increasing, beats from chart start
      bpm_values:      (B,) float64, positive finite BPM values
      active_at_start: (16,) uint8, HOLD_ACTIVE | (kind << 4) for holds entering crop
    """

    chart_id: str
    lanes: np.ndarray
    times_ms: np.ndarray
    beats: np.ndarray
    bpm_beats: np.ndarray
    bpm_values: np.ndarray
    active_at_start: np.ndarray

    def __len__(self) -> int:
        return int(self.lanes.shape[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> str:
    """Verify every file listed in MANIFEST.sha256 and return the corpus fingerprint."""
    manifest_path = root / "MANIFEST.sha256"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing MANIFEST.sha256 in {root}")
    raw = manifest_path.read_bytes()
    entries = [line.strip() for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not entries:
        raise ValueError("MANIFEST.sha256 is empty")
    seen: set[str] = set()
    for line in entries:
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed MANIFEST.sha256 line: {line!r}")
        expected, name = parts
        if name in seen:
            raise ValueError(f"Duplicate entry in MANIFEST.sha256: {name!r}")
        seen.add(name)
        target = root / name
        if not target.is_file():
            raise FileNotFoundError(f"Missing corpus file listed in manifest: {name}")
        actual = sha256_file(target)
        if actual != expected:
            raise ValueError(f"{name} SHA-256 mismatch: expected {expected}, got {actual}")
    return hashlib.sha256(raw).hexdigest()


def _readonly(array: np.ndarray) -> np.ndarray:
    view = array.view()
    view.flags.writeable = False
    return view


def validate_lane_bytes(lanes: np.ndarray, *, context: str = "") -> None:
    """Validate array shape, dtype, reserved bits, and hold-kind invariant."""
    prefix = f"{context}: " if context else ""
    if lanes.ndim != 2 or lanes.dtype != np.uint8:
        raise ValueError(f"{prefix}lanes must be 2D uint8, got shape={lanes.shape} dtype={lanes.dtype}")
    if (lanes & RESERVED_MASK).any():
        raise ValueError(f"{prefix}lanes contains nonzero reserved bits (0xC0)")
    orphan_kind = ((lanes & HOLD_KIND_MASK) != 0) & ((lanes & HOLD_BITS) == 0)
    if orphan_kind.any():
        raise ValueError(f"{prefix}lanes has nonzero HOLD_KIND without any hold bit set")


def validate_hold_state(lanes: np.ndarray, *, context: str = "") -> None:
    """Verify valid hold start/active/end state machine on every column."""
    prefix = f"{context}: " if context else ""
    validate_lane_bytes(lanes, context=context)
    n_rows, n_cols = lanes.shape
    for col in range(n_cols):
        column = lanes[:, col]
        holding = False
        open_row = -1
        for row in np.flatnonzero(column & HOLD_BITS).tolist():
            value = int(column[row])
            has_end = bool(value & int(HOLD_END))
            has_start = bool(value & int(HOLD_START))
            has_active = bool(value & int(HOLD_ACTIVE))
            if has_end:
                if not holding:
                    raise ValueError(f"{prefix}col {col} row {row}: orphan HOLD_END")
                holding = False
            elif has_active:
                if not holding:
                    raise ValueError(f"{prefix}col {col} row {row}: HOLD_ACTIVE outside open hold")
            if has_start:
                if holding:
                    raise ValueError(
                        f"{prefix}col {col} row {row}: nested HOLD_START inside hold from row {open_row}"
                    )
                if has_active:
                    raise ValueError(f"{prefix}col {col} row {row}: HOLD_START cannot carry HOLD_ACTIVE")
                holding = True
                open_row = row
        if holding:
            raise ValueError(f"{prefix}col {col} row {open_row}: unclosed hold at chart end")
    if n_rows > 0:
        # Ensure active rows sit between every open hold's start and end without gaps.
        for col in range(n_cols):
            column = lanes[:, col]
            if not (column & (HOLD_START | HOLD_END)).any():
                continue
            holding = False
            for row in range(n_rows):
                value = int(column[row])
                if value & int(HOLD_END):
                    holding = False
                elif holding and not (value & int(HOLD_ACTIVE)):
                    raise ValueError(f"{prefix}col {col} row {row}: missing HOLD_ACTIVE inside open hold")
                if value & int(HOLD_START):
                    holding = True


def _validate_offsets(offsets: np.ndarray, total_len: int, n_charts: int, name: str) -> None:
    if offsets.ndim != 1 or offsets.dtype != np.int64:
        raise ValueError(f"{name} must be 1D int64, got shape={offsets.shape} dtype={offsets.dtype}")
    if len(offsets) != n_charts + 1:
        raise ValueError(f"{name} length {len(offsets)} != n_charts + 1 ({n_charts + 1})")
    if offsets[0] != 0 or offsets[-1] != total_len:
        raise ValueError(f"{name} must span [0, {total_len}], got [{offsets[0]}, {offsets[-1]}]")
    if (np.diff(offsets) < 0).any():
        raise ValueError(f"{name} must be nondecreasing")


def canonical_hand_lanes(lanes: np.ndarray, side: Literal[0, 1]) -> np.ndarray:
    """Return a copy of one hand's lanes in canonical order (0=S, 1=nearest .. 7=farthest).

    Input `lanes` must be (T, 16) uint8 in raw_dp coordinates.
    """
    if side not in HAND_COLUMNS:
        raise ValueError(f"side must be 0 (1P) or 1 (2P), got {side!r}")
    if lanes.ndim != 2 or lanes.shape[1] != RAW_DP_LANES:
        raise ValueError(f"expected (T, {RAW_DP_LANES}) raw_dp lanes, got {lanes.shape}")
    return lanes[:, HAND_COLUMNS[side]].copy()


def extract_holds(
    lanes: np.ndarray,
    times_ms: np.ndarray,
    beats: np.ndarray,
) -> tuple[HoldSpan, ...]:
    """Decode hold spans in column order via a forward state machine.

    Works on either (T, 16) raw_dp or (T, 8) canonical_hand arrays.
    Coincident HOLD_END | HOLD_START closes the prior hold using the kind stored
    at its own HOLD_START row, then opens the new hold using the current row's kind.
    """
    validate_lane_bytes(lanes)
    n_rows, n_cols = lanes.shape
    if times_ms.shape != (n_rows,) or beats.shape != (n_rows,):
        raise ValueError("times_ms and beats must match lanes row count")
    holds: list[HoldSpan] = []
    for col in range(n_cols):
        open_idx: int | None = None
        for row in np.flatnonzero(lanes[:, col] & (HOLD_START | HOLD_END)).tolist():
            value = int(lanes[row, col])
            if value & int(HOLD_END):
                if open_idx is None:
                    raise ValueError(f"col {col} row {row}: orphan HOLD_END")
                kind_code = (int(lanes[open_idx, col]) & int(HOLD_KIND_MASK)) >> HOLD_KIND_SHIFT
                holds.append(
                    HoldSpan(
                        col=col,
                        start_idx=open_idx,
                        end_idx=row,
                        start_ms=float(times_ms[open_idx]),
                        end_ms=float(times_ms[row]),
                        start_beat=float(beats[open_idx]),
                        end_beat=float(beats[row]),
                        kind=HOLD_KINDS[kind_code],
                    )
                )
                open_idx = None
            if value & int(HOLD_START):
                if open_idx is not None:
                    raise ValueError(f"col {col} row {row}: nested HOLD_START inside row {open_idx}")
                open_idx = row
        if open_idx is not None:
            raise ValueError(f"col {col} row {open_idx}: unclosed hold")
    holds.sort(key=lambda h: (h.start_idx, h.col))
    return tuple(holds)


def slice_events(ev: ChartEvents, start_idx: int, end_idx: int) -> ChartEvents:
    """Slice exact [start_idx, end_idx) rows while preserving holds active into the crop.

    Coincident HOLD_END | HOLD_START at `start_idx - 1` keeps the newly started
    hold active into `start_idx`. A plain HOLD_END closes the hold before `start_idx`.
    """
    n_rows = len(ev)
    if not (0 <= start_idx <= end_idx <= n_rows):
        raise ValueError(f"slice [{start_idx}, {end_idx}) out of bounds for length {n_rows}")

    active = ev.active_at_start.copy()
    if start_idx > 0:
        # Advance hold state strictly across [0, start_idx) to resolve exact active kinds.
        prefix = ev.lanes[:start_idx]
        for col in range(RAW_DP_LANES):
            state = int(active[col])
            for row in np.flatnonzero(prefix[:, col] & (HOLD_START | HOLD_END)).tolist():
                val = int(prefix[row, col])
                if val & int(HOLD_END):
                    state = 0
                if val & int(HOLD_START):
                    kind_bits = val & int(HOLD_KIND_MASK)
                    state = int(HOLD_ACTIVE) | kind_bits
            active[col] = np.uint8(state)

    return ChartEvents(
        chart_id=ev.chart_id,
        lanes=_readonly(ev.lanes[start_idx:end_idx]),
        times_ms=_readonly(ev.times_ms[start_idx:end_idx]),
        beats=_readonly(ev.beats[start_idx:end_idx]),
        bpm_beats=_readonly(ev.bpm_beats),
        bpm_values=_readonly(ev.bpm_values),
        active_at_start=_readonly(active),
    )


def time_at_beat(ev: ChartEvents, beat: float) -> float:
    """Integrate (bpm_beats, bpm_values) to get wall-clock milliseconds at `beat`."""
    if beat < 0 or not np.isfinite(beat):
        raise ValueError(f"beat must be finite and >= 0, got {beat!r}")
    if len(ev.bpm_beats) == 0:
        raise ValueError(f"chart {ev.chart_id!r} has an empty BPM track")
    if beat == 0.0:
        return 0.0

    # Segment 0 applies starting at beat 0 even if bpm_beats[0] > 0.
    total_ms = 0.0
    prev_beat = 0.0
    current_bpm = float(ev.bpm_values[0])
    for seg_beat, seg_bpm in zip(ev.bpm_beats.tolist(), ev.bpm_values.tolist()):
        if seg_beat >= beat:
            break
        if seg_beat > prev_beat:
            total_ms += (seg_beat - prev_beat) * 60_000.0 / current_bpm
            prev_beat = seg_beat
        current_bpm = float(seg_bpm)
    total_ms += (beat - prev_beat) * 60_000.0 / current_bpm
    return total_ms


class Corpus:
    """Read-only view of a schema_version=1 corpus with sealed test split by default."""

    def __init__(
        self,
        root: Path,
        fingerprint: str,
        info: dict,
        table: pd.DataFrame,
        offsets: np.ndarray,
        lanes: np.ndarray,
        times_ms: np.ndarray,
        beats: np.ndarray,
        bpm_offsets: np.ndarray,
        bpm_beats: np.ndarray,
        bpm_values: np.ndarray,
        *,
        allow_test: bool,
    ) -> None:
        self.path = root
        self.fingerprint = fingerprint
        self._info = info
        self._table = table
        self._offsets = _readonly(offsets)
        self._lanes = _readonly(lanes)
        self._times_ms = _readonly(times_ms)
        self._beats = _readonly(beats)
        self._bpm_offsets = _readonly(bpm_offsets)
        self._bpm_beats = _readonly(bpm_beats)
        self._bpm_values = _readonly(bpm_values)
        self._allow_test = allow_test
        self._splits = tuple(table["split"].astype(str).tolist())
        self._chart_ids = tuple(table["chart_id"].astype(str).tolist())

    @classmethod
    def open(cls, path: str | Path, *, allow_test: bool = False) -> Corpus:
        """Open and verify a corpus directory. Test split is sealed unless allow_test=True."""
        root = Path(path)
        fingerprint = verify_manifest(root)
        info = json.loads((root / "dataset_info.json").read_text(encoding="utf-8"))
        if info.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version={info.get('schema_version')!r}, expected {SCHEMA_VERSION}"
            )

        table = pd.read_parquet(root / "charts.parquet")
        missing_cols = [c for c in REQUIRED_TABLE_COLUMNS if c not in table.columns]
        if missing_cols:
            raise ValueError(f"charts.parquet missing required columns: {missing_cols}")
        for col in STRING_COLUMNS:
            if table[col].isna().any():
                raise ValueError(f"charts.parquet column {col!r} contains null values")
        if table["chart_id"].duplicated().any():
            raise ValueError("charts.parquet contains duplicate chart_id values")
        invalid_splits = set(table["split"].astype(str).unique()) - set(SPLITS)
        if invalid_splits:
            raise ValueError(f"charts.parquet contains invalid splits: {sorted(invalid_splits)}")
        # Enforce strict song-grouped split separation.
        group_split_counts = table.groupby("song_group_id")["split"].nunique()
        if (group_split_counts > 1).any():
            raise ValueError("song_group_id overlaps across multiple splits")

        n_charts = len(table)
        with np.load(root / "events.npz", allow_pickle=False) as arrays:
            missing_arrs = [k for k in REQUIRED_EVENT_ARRAYS if k not in arrays.files]
            if missing_arrs:
                raise ValueError(f"events.npz missing required arrays: {missing_arrs}")
            offsets = arrays["offsets"]
            lanes = arrays["lanes"]
            times_ms = arrays["times_ms"]
            beats = arrays["beats"]
            bpm_offsets = arrays["bpm_offsets"]
            bpm_beats = arrays["bpm_beats"]
            bpm_values = arrays["bpm_values"]

        n_events = lanes.shape[0]
        if lanes.ndim != 2 or lanes.shape[1] != RAW_DP_LANES:
            raise ValueError(f"lanes must have shape (N, {RAW_DP_LANES}), got {lanes.shape}")
        validate_lane_bytes(lanes, context="events.npz")
        _validate_offsets(offsets, n_events, n_charts, "offsets")

        if times_ms.shape != (n_events,) or times_ms.dtype != np.float64:
            raise ValueError(f"times_ms must be ({n_events},) float64")
        if beats.shape != (n_events,) or beats.dtype != np.float64:
            raise ValueError(f"beats must be ({n_events},) float64")
        if not np.isfinite(times_ms).all() or not np.isfinite(beats).all():
            raise ValueError("times_ms and beats must contain only finite values")

        n_bpm = bpm_beats.shape[0]
        _validate_offsets(bpm_offsets, n_bpm, n_charts, "bpm_offsets")
        if bpm_beats.shape != (n_bpm,) or bpm_beats.dtype != np.float64:
            raise ValueError(f"bpm_beats must be ({n_bpm},) float64")
        if bpm_values.shape != (n_bpm,) or bpm_values.dtype != np.float64:
            raise ValueError(f"bpm_values must be ({n_bpm},) float64")
        if not np.isfinite(bpm_beats).all() or not np.isfinite(bpm_values).all():
            raise ValueError("bpm_beats and bpm_values must contain only finite values")
        if (bpm_values <= 0).any():
            raise ValueError("bpm_values must be strictly positive")

        for i in range(n_charts):
            a, b = int(offsets[i]), int(offsets[i + 1])
            if b - a > 1:
                if (np.diff(times_ms[a:b]) < 0).any() or (np.diff(beats[a:b]) < 0).any():
                    raise ValueError(f"Chart {i} events are not monotonic in time/beats")
            ba, bb = int(bpm_offsets[i]), int(bpm_offsets[i + 1])
            if bb <= ba:
                raise ValueError(f"Chart {i} has an empty BPM track")
            if bpm_beats[ba] < 0:
                raise ValueError(f"Chart {i} has negative bpm_beats")
            if bb - ba > 1 and (np.diff(bpm_beats[ba:bb]) <= 0).any():
                raise ValueError(f"Chart {i} bpm_beats is not strictly increasing")

        return cls(
            root=root,
            fingerprint=fingerprint,
            info=info,
            table=table,
            offsets=offsets,
            lanes=lanes,
            times_ms=times_ms,
            beats=beats,
            bpm_offsets=bpm_offsets,
            bpm_beats=bpm_beats,
            bpm_values=bpm_values,
            allow_test=allow_test,
        )

    def info(self) -> dict:
        return json.loads(json.dumps(self._info))

    def counts(self) -> dict[str, int]:
        """Aggregate chart counts per split (safe when test is sealed)."""
        vc = self._table["split"].value_counts()
        return {split: int(vc.get(split, 0)) for split in SPLITS}

    def table(self, split: SplitName | None = None) -> pd.DataFrame:
        """Return a copy of charts.parquet filtered by split.

        Excludes 'test' when split=None and allow_test=False; raises
        SealedSplitError if split='test' and allow_test=False.
        """
        if split is not None:
            if split not in SPLITS:
                raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
            if split == "test" and not self._allow_test:
                raise SealedSplitError("test split is sealed; open corpus with allow_test=True")
            return self._table[self._table["split"] == split].copy()
        if not self._allow_test:
            return self._table[self._table["split"] != "test"].copy()
        return self._table.copy()

    def chart_indices(self, split: SplitName) -> np.ndarray:
        """Return integer row indices for the given split."""
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        if split == "test" and not self._allow_test:
            raise SealedSplitError("test split is sealed; open corpus with allow_test=True")
        return np.flatnonzero(self._table["split"].to_numpy() == split)

    def events(self, idx: int) -> ChartEvents:
        """Return read-only ChartEvents for row index `idx`."""
        i = int(idx)
        if not (0 <= i < len(self._chart_ids)):
            raise IndexError(f"chart index {i} out of range [0, {len(self._chart_ids)})")
        if self._splits[i] == "test" and not self._allow_test:
            raise SealedSplitError(f"chart {i} belongs to the sealed test split")
        a, b = int(self._offsets[i]), int(self._offsets[i + 1])
        ba, bb = int(self._bpm_offsets[i]), int(self._bpm_offsets[i + 1])
        return ChartEvents(
            chart_id=self._chart_ids[i],
            lanes=_readonly(self._lanes[a:b]),
            times_ms=_readonly(self._times_ms[a:b]),
            beats=_readonly(self._beats[a:b]),
            bpm_beats=_readonly(self._bpm_beats[ba:bb]),
            bpm_values=_readonly(self._bpm_values[ba:bb]),
            active_at_start=_readonly(np.zeros(RAW_DP_LANES, dtype=np.uint8)),
        )
