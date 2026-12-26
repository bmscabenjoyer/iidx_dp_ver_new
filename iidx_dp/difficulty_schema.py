"""Feature-selection schema and variant contracts for difficulty modeling."""

from dataclasses import dataclass
from typing import Literal

InputMode = Literal["full", "explicit_only", "mirror_invariant"]

BASE_EXPLICIT_NAMES: tuple[str, ...] = (
    # Density & local burst
    "log_judged_rate_1p",
    "log_judged_rate_2p",
    "log_judged_rate_total",
    "log_peak_1s_1p",
    "log_peak_1s_2p",
    "log_peak_1s_total",
    "log_onset_group_rate",
    # Speed & local soflan
    "log_eff_bpm_rel",
    "local_bpm_log_jump",
    "intra_unit_bpm_log_span",
    # Per-hand pattern pressure 1P
    "mean_chord_1p",
    "heavy_chord_rate_1p",
    "jack_rate_1p",
    "fast_landing_rate_1p",
    "muri_scratch_rate_1p",
    "home_conflict_rate_1p",
    # Per-hand pattern pressure 2P
    "mean_chord_2p",
    "heavy_chord_rate_2p",
    "jack_rate_2p",
    "fast_landing_rate_2p",
    "muri_scratch_rate_2p",
    "home_conflict_rate_2p",
    # Per-hand hold mechanics 1P — CN (kind=0) != HCN (kind=1)
    "cn_time_frac_1p",
    "hcn_time_frac_1p",
    "hcn_mean_lanes_1p",
    "scr_hold_time_frac_1p",
    "scr_junction_rate_1p",
    "tap_during_hold_ratio_1p",
    # Per-hand hold mechanics 2P
    "cn_time_frac_2p",
    "hcn_time_frac_2p",
    "hcn_mean_lanes_2p",
    "scr_hold_time_frac_2p",
    "scr_junction_rate_2p",
    "tap_during_hold_ratio_2p",
    # Two-hand coordination & balance
    "sync_lt1ms_ratio",
    "zure_1_18ms_ratio",
    "async_gt18ms_ratio",
    "opp_hold_tap_ratio",
    "signed_hand_balance",
    "abs_hand_imbalance",
)
assert len(BASE_EXPLICIT_NAMES) == 40

EXTRA_EXPLICIT_NAMES: tuple[str, ...] = (
    "log_scr_stream_180_1p",
    "log_scr_stream_180_2p",
    "log_scr_fast_120_1p",
    "log_scr_fast_120_2p",
    "log_peak_1s_scr_1p",
    "log_peak_1s_scr_2p",
    "log_scr_with_key_1p",
    "log_scr_with_key_2p",
    "log_jump_scr_250_1p",
    "log_jump_scr_250_2p",
    "log_ring_trill_23_1p",
    "log_ring_trill_23_2p",
    "log_wide_17_1p",
    "log_wide_17_2p",
)
assert len(EXTRA_EXPLICIT_NAMES) == 14

EXPLICIT_DIFF_NAMES: tuple[str, ...] = BASE_EXPLICIT_NAMES + EXTRA_EXPLICIT_NAMES
EXPLICIT_DIFF_DIM: int = len(EXPLICIT_DIFF_NAMES)
assert EXPLICIT_DIFF_DIM == 54

EXPLICIT_SIGNED_NAMES: tuple[str, ...] = ("signed_hand_balance",)

SPARSE_LOG1P_NAMES: tuple[str, ...] = (
    "local_bpm_log_jump",
    "intra_unit_bpm_log_span",
    *(
        f"{prefix}_{side}"
        for side in ("1p", "2p")
        for prefix in (
            "mean_chord",
            "heavy_chord_rate",
            "jack_rate",
            "fast_landing_rate",
            "muri_scratch_rate",
            "home_conflict_rate",
            "cn_time_frac",
            "hcn_time_frac",
            "hcn_mean_lanes",
            "scr_hold_time_frac",
            "scr_junction_rate",
            "tap_during_hold_ratio",
        )
    ),
    "sync_lt1ms_ratio",
    "zure_1_18ms_ratio",
    "async_gt18ms_ratio",
    "opp_hold_tap_ratio",
)
assert len(SPARSE_LOG1P_NAMES) == 30


def explicit_mirror_pairs(
    names: tuple[str, ...],
) -> tuple[tuple[str, str], ...]:
    """Return `(1p_name, 2p_name)` pairs; reject duplicates/incomplete pairs."""
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"Duplicate explicit feature name: {name!r}")
        seen.add(name)

    name_set = set(names)
    pairs: list[tuple[str, str]] = []
    unmatched_1p: list[str] = []
    for name in names:
        if not name.endswith("_1p"):
            continue
        partner = name[:-3] + "_2p"
        if partner not in name_set:
            unmatched_1p.append(name)
            continue
        pairs.append((name, partner))

    orphan_2p = [
        name
        for name in names
        if name.endswith("_2p") and (name[:-3] + "_1p") not in name_set
    ]
    if unmatched_1p or orphan_2p:
        details: list[str] = unmatched_1p + orphan_2p
        raise ValueError(f"Incomplete explicit mirror pairs: {details}")

    return tuple(pairs)


def explicit_mirror_indices(
    names: tuple[str, ...],
) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Return paired indices and signed-column indices for `names`."""
    pairs = explicit_mirror_pairs(names)
    index_of = {name: index for index, name in enumerate(names)}
    pair_indices = tuple(
        (index_of[name_1p], index_of[name_2p])
        for name_1p, name_2p in pairs
    )
    signed_indices = tuple(
        index_of[name]
        for name in EXPLICIT_SIGNED_NAMES
        if name in index_of
    )
    return pair_indices, signed_indices


EXPLICIT_PAIR_INDICES, EXPLICIT_SIGNED_INDICES = explicit_mirror_indices(
    EXPLICIT_DIFF_NAMES
)


def _reject_duplicates(names: tuple[str, ...]) -> None:
    seen: set[str] = set()
    for name in names:
        if name in seen:
            raise ValueError(f"Duplicate explicit feature name: {name!r}")
        seen.add(name)


def resolve_explicit_selection(
    explicit_names: tuple[str, ...],
    source_names: tuple[str, ...],
) -> tuple[int, ...]:
    """Map `explicit_names` onto indices into a target feature source."""
    _reject_duplicates(explicit_names)
    _reject_duplicates(source_names)
    source_index = {name: index for index, name in enumerate(source_names)}
    for name in explicit_names:
        if name not in source_index:
            raise ValueError(f"Missing required explicit feature: {name!r}")
    explicit_mirror_indices(explicit_names)
    return tuple(source_index[name] for name in explicit_names)


def resolve_log1p_indices(
    explicit_names: tuple[str, ...],
    log1p_names: tuple[str, ...],
) -> tuple[int, ...]:
    """Return indices into `explicit_names` for the log1p-transformed subset."""
    _reject_duplicates(log1p_names)
    explicit_set = set(explicit_names)
    for name in log1p_names:
        if name not in explicit_set:
            raise ValueError(f"Missing required explicit feature: {name!r}")
    log1p_set = set(log1p_names)
    return tuple(
        index
        for index, name in enumerate(explicit_names)
        if name in log1p_set
    )


@dataclass(frozen=True)
class VariantSpec:
    name: str
    explicit_names: tuple[str, ...]
    input_mode: InputMode
    use_stamina: bool
    use_soflan_penalty: bool
    collapse_to_segments: bool
    use_simulator: bool
    log1p_names: tuple[str, ...]
    exp_std_floor: float


ALL_VARIANTS: tuple[str, ...] = (
    "B0",
    "B1",
    "B2",
    "M0",
    "M1",
    "A1",
    "A2",
    "S1",
    "S2_LOG",
    "S2_FLOOR",
    "S3",
    "S4",
)


def _make_spec(
    name: str,
    explicit_names: tuple[str, ...],
    input_mode: InputMode,
    use_stamina: bool = False,
    use_soflan_penalty: bool = False,
    collapse_to_segments: bool = False,
    use_simulator: bool = True,
    log1p_names: tuple[str, ...] = (),
    exp_std_floor: float = 1e-3,
) -> VariantSpec:
    return VariantSpec(
        name=name,
        explicit_names=explicit_names,
        input_mode=input_mode,
        use_stamina=use_stamina,
        use_soflan_penalty=use_soflan_penalty,
        collapse_to_segments=collapse_to_segments,
        use_simulator=use_simulator,
        log1p_names=log1p_names,
        exp_std_floor=exp_std_floor,
    )


VARIANT_SPECS: dict[str, VariantSpec] = {
    "B1": _make_spec(
        name="B1",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="explicit_only",
    ),
    "B2": _make_spec(
        name="B2",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="full",
        use_simulator=False,
    ),
    "M0": _make_spec(
        name="M0",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="full",
    ),
    "M1": _make_spec(
        name="M1",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="full",
        use_stamina=True,
    ),
    "A1": _make_spec(
        name="A1",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="full",
        collapse_to_segments=True,
    ),
    "A2": _make_spec(
        name="A2",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="mirror_invariant",
    ),
    "S1": _make_spec(
        name="S1",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="mirror_invariant",
        use_stamina=True,
    ),
    "S2_LOG": _make_spec(
        name="S2_LOG",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="mirror_invariant",
        log1p_names=SPARSE_LOG1P_NAMES,
    ),
    "S2_FLOOR": _make_spec(
        name="S2_FLOOR",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="mirror_invariant",
        exp_std_floor=0.25,
    ),
    "S3": _make_spec(
        name="S3",
        explicit_names=EXPLICIT_DIFF_NAMES,
        input_mode="mirror_invariant",
    ),
    "S4": _make_spec(
        name="S4",
        explicit_names=BASE_EXPLICIT_NAMES,
        input_mode="mirror_invariant",
        use_soflan_penalty=True,
    ),
}


def get_variant_spec(variant: str) -> VariantSpec:
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown difficulty variant: {variant!r}")
    return VARIANT_SPECS[variant]
