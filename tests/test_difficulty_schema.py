import unittest

from iidx_dp.difficulty_schema import (
    ALL_VARIANTS,
    BASE_EXPLICIT_NAMES,
    EXPLICIT_DIFF_DIM,
    EXPLICIT_DIFF_NAMES,
    EXPLICIT_PAIR_INDICES,
    EXPLICIT_SIGNED_INDICES,
    EXTRA_EXPLICIT_NAMES,
    SPARSE_LOG1P_NAMES,
    VARIANT_SPECS,
    VariantSpec,
    explicit_mirror_indices,
    explicit_mirror_pairs,
    get_variant_spec,
    resolve_explicit_selection,
    resolve_log1p_indices,
)


def _fields(spec: VariantSpec) -> dict[str, object]:
    return {
        "explicit_names": spec.explicit_names,
        "input_mode": spec.input_mode,
        "use_stamina": spec.use_stamina,
        "use_soflan_penalty": spec.use_soflan_penalty,
        "collapse_to_segments": spec.collapse_to_segments,
        "use_simulator": spec.use_simulator,
        "log1p_names": spec.log1p_names,
        "exp_std_floor": spec.exp_std_floor,
    }


class DifficultySchemaTest(unittest.TestCase):
    def test_variant_contracts_are_single_change(self) -> None:
        base_fields = {
            "explicit_names": BASE_EXPLICIT_NAMES,
            "input_mode": "mirror_invariant",
            "use_stamina": False,
            "use_soflan_penalty": False,
            "collapse_to_segments": False,
            "use_simulator": True,
            "log1p_names": (),
            "exp_std_floor": 1e-3,
        }
        expected = {
            "B1": dict(base_fields, input_mode="explicit_only"),
            "B2": dict(base_fields, input_mode="full", use_simulator=False),
            "M0": dict(base_fields, input_mode="full"),
            "M1": dict(base_fields, input_mode="full", use_stamina=True),
            "A1": dict(base_fields, input_mode="full", collapse_to_segments=True),
            "A2": dict(base_fields),
            "S1": dict(base_fields, use_stamina=True),
            "S2_LOG": dict(base_fields, log1p_names=SPARSE_LOG1P_NAMES),
            "S2_FLOOR": dict(base_fields, exp_std_floor=0.25),
            "S3": dict(base_fields, explicit_names=EXPLICIT_DIFF_NAMES),
            "S4": dict(base_fields, use_soflan_penalty=True),
        }
        self.assertEqual(set(VARIANT_SPECS), set(expected))
        self.assertNotIn("S2", ALL_VARIANTS)
        self.assertNotIn("S2", VARIANT_SPECS)
        self.assertEqual(ALL_VARIANTS, ("B0", *expected))

        for name, spec in VARIANT_SPECS.items():
            self.assertEqual(spec.name, name)
            self.assertEqual(_fields(spec), expected[name])

        with self.assertRaisesRegex(
            ValueError, r"^Unknown difficulty variant"
        ):
            get_variant_spec("S2")

        a2 = _fields(VARIANT_SPECS["A2"])
        for name in ("S1", "S2_LOG", "S2_FLOOR", "S3", "S4"):
            fields = _fields(VARIANT_SPECS[name])
            changed = [
                key for key in fields if fields[key] != a2[key]
            ]
            self.assertEqual(
                len(changed), 1, msg=f"{name} changed fields: {changed}"
            )

    def test_mirror_pairs_cover_every_side_column(self) -> None:
        self.assertEqual(
            len(BASE_EXPLICIT_NAMES), 40
        )
        self.assertEqual(len(EXPLICIT_DIFF_NAMES), 54)
        self.assertEqual(EXPLICIT_DIFF_DIM, 54)
        self.assertEqual(len(EXTRA_EXPLICIT_NAMES), 14)
        self.assertEqual(
            EXPLICIT_DIFF_NAMES,
            BASE_EXPLICIT_NAMES + EXTRA_EXPLICIT_NAMES,
        )
        self.assertEqual(
            EXPLICIT_DIFF_NAMES[38], "signed_hand_balance"
        )
        self.assertEqual(BASE_EXPLICIT_NAMES[-2:], (
            "signed_hand_balance",
            "abs_hand_imbalance",
        ))

        base_pairs, base_signed = explicit_mirror_indices(
            BASE_EXPLICIT_NAMES
        )
        self.assertEqual(len(base_pairs), 14)
        self.assertEqual(base_signed, (38,))

        all_pairs, all_signed = explicit_mirror_indices(
            EXPLICIT_DIFF_NAMES
        )
        self.assertEqual(len(all_pairs), 21)
        self.assertEqual(all_signed, (38,))
        self.assertEqual(base_pairs, EXPLICIT_PAIR_INDICES[:14])
        self.assertEqual(all_pairs, EXPLICIT_PAIR_INDICES)
        self.assertEqual(all_signed, EXPLICIT_SIGNED_INDICES)

        # No duplicated or missed side columns.
        side_names = set()
        for pair_1p, pair_2p in explicit_mirror_pairs(
            EXPLICIT_DIFF_NAMES
        ):
            side_names.add(pair_1p)
            side_names.add(pair_2p)
        expected_side = {
            name
            for name in EXPLICIT_DIFF_NAMES
            if name.endswith("_1p") or name.endswith("_2p")
        }
        self.assertEqual(side_names, expected_side)

        # Missing 2P partner.
        with self.assertRaisesRegex(
            ValueError, r"^Incomplete explicit mirror pairs"
        ):
            explicit_mirror_indices(
                ("mean_chord_1p", "signed_hand_balance")
            )

        # Orphan 2P partner.
        with self.assertRaisesRegex(
            ValueError, r"^Incomplete explicit mirror pairs"
        ):
            explicit_mirror_indices(
                ("mean_chord_2p", "signed_hand_balance")
            )

        # Duplicate names.
        with self.assertRaisesRegex(
            ValueError, r"^Duplicate explicit feature name"
        ):
            explicit_mirror_pairs(
                ("mean_chord_1p", "mean_chord_2p", "mean_chord_1p")
            )
        with self.assertRaisesRegex(
            ValueError, r"^Duplicate explicit feature name"
        ):
            resolve_explicit_selection(
                ("mean_chord_1p", "mean_chord_1p", "mean_chord_2p"),
                EXPLICIT_DIFF_NAMES,
            )
        with self.assertRaisesRegex(
            ValueError, r"^Duplicate explicit feature name"
        ):
            resolve_explicit_selection(
                ("mean_chord_1p", "mean_chord_2p"),
                ("mean_chord_1p", "mean_chord_2p", "mean_chord_1p"),
            )

    def test_sparse_log_transform_is_name_based(self) -> None:
        self.assertEqual(len(SPARSE_LOG1P_NAMES), 30)
        self.assertEqual(len(set(SPARSE_LOG1P_NAMES)), 30)
        self.assertTrue(
            set(SPARSE_LOG1P_NAMES).issubset(BASE_EXPLICIT_NAMES)
        )

        prefixes = (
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
        expected = {
            "local_bpm_log_jump",
            "intra_unit_bpm_log_span",
            *(f"{prefix}_{side}" for side in ("1p", "2p") for prefix in prefixes),
            "sync_lt1ms_ratio",
            "zure_1_18ms_ratio",
            "async_gt18ms_ratio",
            "opp_hold_tap_ratio",
        }
        self.assertEqual(set(SPARSE_LOG1P_NAMES), expected)

        excluded = {
            "log_eff_bpm_rel",
            "signed_hand_balance",
            *EXTRA_EXPLICIT_NAMES,
        }
        self.assertTrue(excluded.isdisjoint(SPARSE_LOG1P_NAMES))
        self.assertIn("log_judged_rate_1p", BASE_EXPLICIT_NAMES)
        self.assertNotIn("log_judged_rate_1p", SPARSE_LOG1P_NAMES)

        # Resolved columns must not depend on source_name ordering.
        explicit_names = BASE_EXPLICIT_NAMES
        reversed_source = tuple(reversed(explicit_names))
        selection_a = resolve_explicit_selection(
            explicit_names, explicit_names
        )
        selection_b = resolve_explicit_selection(
            explicit_names, reversed_source
        )
        self.assertEqual(selection_a, tuple(range(40)))
        self.assertEqual(
            [explicit_names[i] for i in selection_a],
            [reversed_source[i] for i in selection_b],
        )

        log1p_a = resolve_log1p_indices(
            explicit_names, SPARSE_LOG1P_NAMES
        )
        log1p_b = resolve_log1p_indices(
            tuple(reversed(explicit_names)), SPARSE_LOG1P_NAMES
        )
        self.assertEqual(len(log1p_a), 30)
        self.assertEqual(len(log1p_b), 30)
        self.assertEqual(
            {explicit_names[i] for i in log1p_a},
            expected,
        )
        self.assertEqual(
            {explicit_names[::-1][i] for i in log1p_b},
            expected,
        )

        with self.assertRaisesRegex(
            ValueError, r"^Duplicate explicit feature name"
        ):
            resolve_log1p_indices(
                explicit_names,
                ("local_bpm_log_jump", "local_bpm_log_jump"),
            )
        with self.assertRaisesRegex(
            ValueError, r"^Missing required explicit feature"
        ):
            resolve_log1p_indices(
                explicit_names,
                ("log_eff_bpm_rel", "not_a_feature"),
            )
        with self.assertRaisesRegex(
            ValueError, r"^Missing required explicit feature"
        ):
            resolve_explicit_selection(
                ("mean_chord_1p", "mean_chord_2p", "not_a_feature"),
                EXPLICIT_DIFF_NAMES,
            )


if __name__ == "__main__":
    unittest.main()
