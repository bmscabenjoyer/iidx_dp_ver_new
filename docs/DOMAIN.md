# IIDX DP Domain & Data Reference

A concise reference for facts, assumptions, and data realities needed when designing models in this repo. Always separate **game rules**, **project assumptions**, and **empirical observations**. A fuller reference with external citations lives at `../../IIDX_DP_DOMAIN.md` (outside Git).

## 1. Controls & Coordinate Conventions

Double Play is one player operating **14 keys and 2 turntables**. Usually left hand plays 1P and right hand plays 2P. Keys `1/3/5/7` are the lower white row; `2/4/6` are the upper black row; turntables sit outside each key bank. Lane-number distance is only a rough proxy for physical distance.

| Control | Raw column | Canonical hand coordinate |
| --- | --- | --- |
| P1 scratch | 0 | 0 |
| P1 keys 1–7 | 1–7 | 1–7 |
| P2 keys 1–7 | 8–14 | 7–1 (mirrored: `15→0, 14→1, ..., 8→7`) |
| P2 scratch | 15 | 0 |
| Tempo | 16 | BPM × 100 (separate channel) |

- Canonical key **1** is nearest the scratch; key **7** is farthest. Always state whether a number uses raw or canonical coordinates.
- Canonical coordinates align both hands for **pattern similarity**. They do *not* imply equal difficulty for left and right hands.

## 2. Time Grid & Note Types

Schema 4 arrays use **192 rows per 4 beats** (48 rows per beat). Under constant BPM:

```text
row duration (ms)       = 60000 / (48 * BPM)
16th-note interval (ms) = 15000 / BPM
```

At 160 BPM, these are `7.8125 ms` and `93.75 ms`. Integrate tempo segments separately across BPM changes. Keep **both** beat coordinates (rhythm) and elapsed time in `ms` (physical speed).

| Note | Gameplay mechanic | Information to retain |
| --- | --- | --- |
| Tap / Scratch | Single press or platter turn | Onset, control, simultaneous inputs |
| CN (Charge Note) | Press, hold, release on time; both ends judged | Start, active duration, release |
| HCN (Hell Charge Note) | CN-style with continuous gauge gain/loss | Duration, holding/interrupted state |
| BSS (Back-Spin Scratch) | Sustained turn, reverse at end | Active duration, reversal endpoint |
| MSS (Multi-Spin Scratch) | Chained scratch sections with reversals | Every junction and final endpoint |

Dense lane codes in the existing schema: `0=empty`, `1=tap`, `2/3=CN`, `4/5=HCN`, `6/7=BSS`, `8/9=MSS` (endpoint/body pairs). Preserve a release and new start sharing the same timestamp. Any crop starting mid-hold must inherit active hold state.

## 3. Pattern Terms

- **Stair (階段):** ordered lane progression (direction, skips, and start position matter).
- **Trill (トリル):** alternation between two keys (distinct from same-key jacks).
- **Jack (縦連):** repeated activation and release of the same key.
- **Chord (同時押し):** simultaneous inputs; geometry and finger conflict matter beyond size.
- **Axis (軸):** repeated chord sequence keeping one key anchored (distinct from repeating the exact same chord = chord jack).
- **Denim (デニム):** white-key vs. black-key chord alternation.
- **Landing (着地):** fast `keys → scratch → keys` transition including returning accurately to keys.
- **Muri scratch (無理皿):** scratch combined with distant same-side keys (project heuristic: `S + canonical keys 4–7`).
- **Zure (ズレ):** slightly offset notes (e.g., `≤18 ms`) often felt/hit close to a chord.
- **Soflan (ソフラン):** large BPM changes affecting reading difficulty.

## 4. Home-Position Fingering (Hypothesis, Not Ground Truth)

In **canonical** coordinates (2P mirrored):

| Key | Home assignment |
| --- | --- |
| 1 | Little finger |
| 2, 3 | Ring finger |
| 4 | Middle finger |
| 5 | Index or thumb |
| 6 | Index |
| 7 | Thumb |

Under one-finger-per-key, simultaneous `2+3` or `5+6+7` conflicts with this home map. That indicates a **home-map conflict**, not universal unplayability (players use substitutions, slides, and wrist shifts). Chart files contain prescribed notes only, not actual player fingering.

## 5. Gauges & Rating Labels

| Gauge | Start | Clear condition | Key behavior (community reference) |
| --- | --- | --- | --- |
| NORMAL | 22% | Finish ≥ 80% | Recovery depends on note count |
| EASY | 22% | Finish ≥ 80% | Reduced miss penalties |
| ASSISTED EASY | 22% | Finish ≥ 60% | Easier clear threshold |
| HARD | 100% | Survive > 0% | `+0.16` PGREAT/GREAT, `-5/-9` BAD/POOR (halved at ≤ 30%) |
| EX-HARD | 100% | Survive > 0% | `-10/-18` BAD/POOR, no low-life relief |

Repository labels have distinct meanings and scales—never mix columns directly:
- `level`: official ☆1–☆12 chart level.
- `rating_ec` / `rating_hc` / `rating_exh`: Ereter DP12 chart difficulty estimates per lamp (different scales per column).
- `zasa_rating`: community normal-gauge DP difficulty (`rating_stat` duplicates Zasa in the stored snapshot—not independent evidence).
- BMS `δ` levels and Ereter BMS ratings are separate scales from IIDX.
- `count_ec/hc/exh/fc`: aggregate counts without attempt denominators (not clear probabilities).

## 6. Available Shared Corpora & Known Limits

Read-only reference corpora on this machine (not committed):

- **Primary corpus (`../dp_encoder/corpora/v14_dp11_dp12_bms`, ~14 MB, fingerprint `b02385a79d1ea906...`)**
  - Contains `events.npz` (`lanes (events, 16) uint8`, `times` ms, `beats`, `offsets`), `charts.parquet`, `dataset_info.json`, `MANIFEST.sha256`.
  - Song-grouped splits:

| Source | `train` | `val` | `test` (sealed) | Total |
| --- | ---: | ---: | ---: | ---: |
| IIDX DP11 | 573 | 89 | 92 | 754 |
| IIDX DP12 | 494 | 128 | 143 | 765 |
| BMS (`δ`) | 536 | 68 | 97 | 701 |
| **Total** | **1,603** | **285** | **332** | **2,220** |

  - Source distribution notes (`train+val`): BMS has ~1.5× the chord row rate and <0.5× the scratch row rate of DP12, with zero Ereter labels. DP12 has ~46.3% charts containing holds and ~34.5% asynchronous 1P presses (`>18 ms`).
- **Auxiliary corpus (`../iidx_dp_production/data/dbr_sp`, ~5 MB)**
  - 1,059 DBR SP charts (`845 / 113 / 101`, fingerprint `a4485cd4...`), mirrored to both sides with empty scratch. Overlaps with `v14` `val`/`test` songs exist (158 charts including 91 in `test`)—exclude overlaps if ever used.

### Known Data Limitations
1. **No stops or scroll gimmicks:** timestamps derive from charted BPM only (BMS STOPs, mines, and random branches are excluded).
2. **Quantization:** 1/48-beat grid introduces up to ~`6.4 ms` error vs. raw Textage captures.
3. **HBSS conflation:** Hell BSS notes are merged into regular BSS during Textage parsing; BMS holds are all CN.
4. **Approximated hold ends & no play logs:** hold endpoints approximate renderer output; actual player judgments/options are absent.
5. **`diftype` formatting:** stored as literal strings like `"[DP ANOTHER]"` and `"[DP LEGGENDARIA]"`, not short codes.
6. **External collection:** Textage, Ereter, and Zasa are non-redistributable; obtain user approval before any new scraping.
