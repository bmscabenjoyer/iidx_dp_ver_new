# Corpus Data Contract (`schema_version = 1`)

This document defines the canonical on-disk corpus format, Python loader API, coordinate conventions, and invariants for `iidx_dp_ver_new`.

## 1. On-Disk Layout

Each corpus lives in its own immutable directory (gitignored, e.g., `data/v1_dp10_dp12_bms/`):

```text
<corpus_dir>/
  events.npz          # Packed raw event arrays and BPM track (CSR offsets)
  charts.parquet      # One row per chart: identity, group, split, metadata, labels
  dataset_info.json   # Schema version, upstream hashes, split policy, known limits
  MANIFEST.sha256     # SHA-256 of every other file; its own SHA-256 = corpus fingerprint
```

### `events.npz`

| Array | Shape | Dtype | Semantics |
| --- | --- | --- | --- |
| `offsets` | `(n_charts + 1,)` | `int64` | CSR event bounds per chart; `offsets[0] == 0`, `offsets[-1] == n_events`, nondecreasing |
| `lanes` | `(n_events, 16)` | `uint8` | Raw DP coordinates: `0`=P1 S, `1–7`=P1 K1–K7, `8–14`=P2 K1–K7, `15`=P2 S |
| `times_ms` | `(n_events,)` | `float64` | Elapsed wall-clock time from chart start (`ms`), finite & nondecreasing per chart |
| `beats` | `(n_events,)` | `float64` | Musical position from chart start (`4.0` = one standard bar), finite & nondecreasing per chart |
| `bpm_offsets` | `(n_charts + 1,)` | `int64` | CSR tempo-segment bounds per chart (preserves BPM changes during silent rests) |
| `bpm_beats` | `(n_bpm,)` | `float64` | Beat position of each tempo segment start (`>= 0`, strictly increasing per chart) |
| `bpm_values` | `(n_bpm,)` | `float64` | Active BPM (`> 0`, finite) on `[bpm_beats[i], bpm_beats[i + 1])` |

#### `lanes` bitmask (`uint8`)

| Bits | Constant | Meaning |
| --- | --- | --- |
| `0x01` (bit 0) | `TAP` | Single tap or scratch onset |
| `0x02` (bit 1) | `HOLD_START` | Hold start |
| `0x04` (bit 2) | `HOLD_END` | Hold release |
| `0x08` (bit 3) | `HOLD_ACTIVE` | Hold body (strictly between start and end) |
| `0x30` (bits 4–5) | `HOLD_KIND_MASK` | `0=CN`, `1=HCN`, `2=BSS`, `3=MSS` (must be `0` if no hold bit is set) |
| `0xC0` (bits 6–7) | *(reserved)* | Must be `0` |

- **Coincident release + start (`HOLD_END | HOLD_START`):** allowed in the same `(row, col)`. Bits `4–5` belong to the *starting* hold; the ending hold's kind is always resolved forward from its own `HOLD_START` cell.
- **No silent drops:** both hands share event timestamps so cross-hand phase (`Δt`), hold releases, and active holds remain intact. Press-only views belong in downstream model code, never in the corpus loader.

### `charts.parquet`

Always written and read with explicit non-null string handling (so literal titles like `"n/a"` never become `NaN`). One row per chart:

| Group | Columns | Dtypes |
| --- | --- | --- |
| Identity | `chart_id` (unique), `song_group_id`, `source` (`"iidx_dp"` \| `"bms_delta"` \| `"dbr_sp"`), `source_uri` | `string` |
| Split | `split` (`"train"` \| `"val"` \| `"test"`) | `string` |
| Chart metadata | `title`, `diftype` (`"NORMAL"` \| `"HYPER"` \| `"ANOTHER"` \| `"LEGGENDARIA"` \| `""`) | `string` |
| | `level`, `delta_level` | `Int16` (nullable) |
| | `dbr_level`, `bpm_min`, `bpm_max`, `gauge_total` (nullable) | `float32` |
| | `total_ms`, `duration_ms` | `float64` |
| | `n_events` | `int32` |
| | `has_holds`, `has_stops`, `has_mines`, `has_random` | `bool` |
| IIDX Ereter | `iidx_rating_ec`, `iidx_rating_hc`, `iidx_rating_exh`, `iidx_rating_stat` | `float64` (full `sort-value` precision) |
| | `iidx_count_{fc,exh,hc,ec,aaa,aa,a}`, `iidx_analytics_count_{ec,hc,exh}` | `Int64` (nullable; stats and analytics counts kept separate) |
| | `iidx_max_score_pct` | `float64` |
| | `iidx_max_clear_label` | `string` |
| | `iidx_max_clear_code` | `Int8` (nullable) |
| Zasa | `zasa_rating` | `float64` (DP10–12 normal gauge; DP12 duplicates `iidx_rating_stat`) |
| BMS Ereter | `bms_rating_ec`, `bms_rating_hc` | `float64` (full precision, separate scale from IIDX) |
| | `bms_count_{ec,hc}` | `Int64` (nullable) |
| | `bms_rate_{ec,hc}_pct` | `float64` |
| Label provenance | `label_match_method` (`"exact"` \| `"alias"` \| `"fuzzy"` \| `"unmatched"`), `ereter_url` | `string` |
| | `label_match_score` | `float32` |

Missing values use `NaN` (float), `pd.NA` (nullable integer), or `""` (string). Defaults are never synthesized (e.g., missing BMS `#TOTAL` remains null).

## 2. Coordinate Conventions

- **Stored arrays (`raw_dp`):** 16 columns — `0`=P1 scratch, `1–7`=P1 keys 1–7, `8–14`=P2 keys 1–7, `15`=P2 scratch.
- **Canonical hand view (`canonical_hand`):** 8 columns — `0`=scratch, `1`=key nearest scratch, `7`=key farthest from scratch. Side `0` (1P) selects `[0..7]`; side `1` (2P) mirrors `[15, 14, 13, 12, 11, 10, 9, 8]`.

## 3. Loader API & Sealed Test Split

Implemented in [iidx_dp/corpus.py](../iidx_dp/corpus.py):

- `Corpus.open(path, *, allow_test=False)`: verifies `MANIFEST.sha256` and structural invariants. Its `fingerprint` is `sha256(MANIFEST.sha256)`.
- **Test split is sealed by default:** when `allow_test=False`, `table(split="test")`, `chart_indices("test")`, and `events(idx)` for any `test` chart raise `SealedSplitError`. `table(split=None)` excludes `test` rows. `counts()` returns aggregate split sizes only.
- `events(idx)` returns read-only NumPy views (`flags.writeable == False`) inside a frozen `ChartEvents` dataclass carrying `active_at_start`.
- Pure helpers: `canonical_hand_lanes()`, `slice_events()` (computes `active_at_start` for crops entering mid-hold), `extract_holds()`, and `time_at_beat()`.

## 4. Invariants

1. Every file in `MANIFEST.sha256` matches its SHA-256 digest.
2. `offsets` and `bpm_offsets` start at `0`, end at total length, are nondecreasing, and have length `n_charts + 1`.
3. `lanes` has shape `(n_events, 16)`, dtype `uint8`, no reserved bits `0xC0` set, and `HOLD_KIND == 0` wherever no hold bit is set.
4. `times_ms`, `beats`, `bpm_beats`, and `bpm_values` are finite; `times_ms` and `beats` are nondecreasing per chart; `bpm_beats` is strictly increasing and `bpm_values > 0`.
5. Hold state machine (verified on build and in unit tests): no orphan `HOLD_END`, no `HOLD_ACTIVE` outside an open hold, no nested `HOLD_START`, no unclosed hold at chart end.
6. Zero duplicate `chart_id`; zero `song_group_id` overlap across `train` / `val` / `test`.

## 5. Offline Build Scope

Default corpus build (`iidx_dp/build_corpus.py`) reads existing read-only sibling snapshots without network access:

- `../iidx_data`: active DP10, DP11, DP12 (`976 + 754 + 765 = 2,495` charts), plus offline re-parse of `ereter_sources/{ratings,stats_10,stats_11,stats_12}.html` to recover full-precision `sort-value`, analytics counts, and `MAXCL` lamp label/code, plus `zasa_ratings.csv`.
- `../bms_delta_data`: strict `δ`-table charts excluding STOPs, mines, and random branches (`701` charts), retaining full-precision Ereter DPBMS EC/HC ratings and `#TOTAL`.
- **DBR SP** (`../dbr_data`) is excluded from the main corpus and kept separate if ever used.
- Song-to-split assignments from `../dp_encoder/corpora/v14_dp11_dp12_bms` are preserved for existing songs (`test > val > train` precedence) so DP11+DP12 subset evaluations remain comparable and zero `test` songs migrate into `train`/`val`.

Known inherited limitations: Textage timestamps are quantized to 1/48 beat, Hell BSS is conflated into regular BSS, non-MSS hold tails use the `+2` nbar visual-offset approximation, and stops/scroll gimmicks are absent.
