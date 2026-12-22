import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from src.access import archive_code, locate_h5, raw_windows, request
from src.exploration import exploration, load_pairs, paired_summary
from src.files import ROOT, Release, csv_bytes, csv_rows, read_json, root_path, sha256
from src.receipt_chain import audit
from src.reproduce import matches
from src.source_checks import actions, boundary, budgets


class PathTests(unittest.TestCase):
    def test_relative_path_stays_inside_root(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "release"
            root.mkdir()
            (root / "data").mkdir()
            self.assertEqual(root_path(root, "data/../table.csv"), root.resolve() / "table.csv")

    def test_escape_and_absolute_paths_are_rejected(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "release"
            root.mkdir()
            for name in ("../release-other/table.csv", str(root.resolve() / "table.csv")):
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "relative to the release directory"):
                        root_path(root, name)


class PairLoadingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"seed_index": str(seed), "map_index": str(map_index)}
            for seed in (1, 2)
            for map_index in (1, 2)
        ]
        self.release = SimpleNamespace(spec={"short": {"seeds": 2, "maps": 2}}, rows=self.rows_for)

    def rows_for(self, key):
        self.assertEqual(key, "exploration")
        return self.rows

    def test_duplicate_with_complete_grid_is_rejected(self):
        self.rows.append(self.rows[0].copy())
        with self.assertRaisesRegex(ValueError, "duplicate seed"):
            load_pairs(self.release)

    def test_missing_seed_map_combination_is_rejected(self):
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            load_pairs(self.release)


class PairedSummaryTests(unittest.TestCase):
    def test_all_ties(self):
        summary = paired_summary([2, 4, 6], [2, 4, 6])
        self.assertEqual((summary["wins"], summary["ties"], summary["losses"]), (0, 3, 0))
        self.assertEqual(summary["mean_difference"], 0)
        self.assertEqual(summary["percent_of_control"], 0)
        self.assertIsNone(summary["paired_dz"])
        self.assertIsNone(summary["rank_biserial"])

    def test_zero_baseline_and_constant_nonzero_difference(self):
        summary = paired_summary([0, 0, 0], [2, 2, 2])
        self.assertEqual(summary["mean_difference"], 2)
        self.assertIsNone(summary["percent_of_control"])
        self.assertIsNone(summary["paired_dz"])
        self.assertEqual(summary["rank_biserial"], 1)

    def test_signed_ranks_average_tied_magnitudes_and_skip_zero(self):
        summary = paired_summary([5] * 6, [5, 6, 4, 8, 8, 0])
        self.assertEqual((summary["wins"], summary["ties"], summary["losses"]), (3, 1, 2))
        # Average ranks are 1.5 for magnitude 1, 3.5 for magnitude 3, and 5 for magnitude 5.
        positive_rank_sum = 1.5 + 3.5 + 3.5
        negative_rank_sum = 1.5 + 5
        self.assertAlmostEqual(
            summary["rank_biserial"],
            (positive_rank_sum - negative_rank_sum) / (positive_rank_sum + negative_rank_sum),
        )

    def test_negative_observations_are_rejected_in_either_arm(self):
        for control, arm in (([-1, 2], [0, 2]), ([0, 2], [-1, 2])):
            with self.subTest(control=control, arm=arm):
                with self.assertRaisesRegex(ValueError, "nonnegative"):
                    paired_summary(control, arm)

    def test_published_smoke_outcomes(self):
        expected = read_json(ROOT / "results" / "exploration.json")["d6"]["intact"]
        actual = exploration(Release())["d6"]["intact"]
        for field in ("pairs", "wins", "ties", "losses"):
            with self.subTest(field=field):
                self.assertEqual(actual[field], expected[field])
        matches(actual["mean_difference"], expected["mean_difference"])


class ActionTableTests(unittest.TestCase):
    def setUp(self):
        release = Release()
        self.rows = release.rows("actions")
        self.release = SimpleNamespace(
            spec={"short": {"seeds": 16, "maps": 48}},
            root=release.root,
            rows=self.rows_for,
        )

    def rows_for(self, key):
        self.assertEqual(key, "actions")
        return self.rows

    def test_complete_table_matches_the_archived_report(self):
        report = actions(self.release)
        expected = read_json(self.release.root / "results/actions.json")
        observed = report["observed_counts"]
        self.assertEqual(
            {arm: {v: observed[arm][v] for v in c} for arm, c in expected.items()}, expected
        )

    def test_swapped_dimensions_reject_map_indices_above_the_table_size(self):
        self.release.spec = {"short": {"seeds": 48, "maps": 16}}
        with self.assertRaisesRegex(ValueError, "outside the configured seed or map range"):
            actions(self.release)

    def test_out_of_range_map_index_is_rejected(self):
        self.rows[0]["map_index"] = "49"
        with self.assertRaisesRegex(ValueError, "outside the configured seed or map range"):
            actions(self.release)

    def test_zero_padded_map_index_duplicates_an_integer_game(self):
        row = next(
            row
            for row in self.rows
            if (row["arm"], row["seed_index"], row["map_index"]) == ("all-zero", "1", "2")
        )
        row["map_index"] = "01"
        with self.assertRaisesRegex(ValueError, "Duplicate game"):
            actions(self.release)

    def test_unknown_verb_is_rejected(self):
        for arm in ("all-zero", "intact", "unstimulated"):
            row = next(r for r in self.rows if r["arm"] == arm)
            row["verbs"] = f"{row['verbs']}|idle"
        with self.assertRaisesRegex(ValueError, "Unexpected action verb 'idle'"):
            actions(self.release)

    def test_trailing_separator_empty_verb_is_rejected(self):
        for arm in ("all-zero", "intact", "unstimulated"):
            row = next(r for r in self.rows if r["arm"] == arm)
            row["verbs"] = f"{row['verbs']}|"
        with self.assertRaisesRegex(ValueError, "Unexpected action verb ''"):
            actions(self.release)

    def test_empty_and_missing_verbs_are_rejected(self):
        self.rows[0]["verbs"] = ""
        with self.assertRaisesRegex(ValueError, "Unexpected action verb ''"):
            actions(self.release)

        self.rows[0]["verbs"] = None
        with self.assertRaisesRegex(ValueError, "Missing verbs value"):
            actions(self.release)

    def test_wrong_verb_count_with_known_verbs_is_rejected(self):
        for extra in (lambda verbs: f"{verbs}|drink", lambda verbs: "|".join(verbs.split("|")[:5])):
            rows = [dict(r) for r in self.rows]
            for arm in ("all-zero", "intact", "unstimulated"):
                row = next(r for r in rows if r["arm"] == arm)
                row["verbs"] = extra(row["verbs"])
            release = SimpleNamespace(
                spec=self.release.spec, root=self.release.root, rows=lambda _k, r=rows: r
            )
            with self.subTest(verbs=rows[0]["verbs"]):
                with self.assertRaisesRegex(ValueError, "Expected 6 action verbs"):
                    actions(release)


class BoundaryContrastTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "data").mkdir()
        (root / "results").mkdir()
        (root / "data/input_hashes.json").write_bytes(b"{}")
        config = root / "study.yaml"
        config.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "boundary_difference_threshold": "1E-10",
                    "inputs": {"boundary": "data/boundary.csv"},
                }
            ),
            encoding="utf-8",
        )
        arms = ("all-zero", "intact", "shuffled")
        rows = [
            {
                "scene": "thirst",
                "seed_index": "1",
                "map_index": "1",
                "arm": arm,
                "cut": "1",
                "r1_recorded": "0.5",
                "r1_native": "0.5",
            }
            for arm in arms
        ]
        (root / "data/boundary.csv").write_bytes(csv_bytes(rows))
        groups = [
            {
                "scene": "thirst",
                "arm": arm,
                "n": "1",
                "cut": "1",
                "above_threshold": "0",
                "positive": "0",
                "negative": "0",
                "mean_recorded": "0.5",
                "mean_native": "0.5",
                "mean_signed_delta": "0",
                "min_signed": "0",
                "max_signed": "0",
            }
            for arm in arms
        ]
        (root / "results/boundary_groups.csv").write_bytes(csv_bytes(groups))
        self.release = Release(root=root, config=config.name)

    def write_contrast(self, scene, contrast):
        rows = [
            {
                "scene": scene,
                "n": "1",
                "contrast": contrast,
                "change_in_mean_contrast": "0",
            }
        ]
        path = self.release.root / "results/boundary_contrasts.csv"
        path.write_bytes(csv_bytes(rows))

    def test_group_missing_from_boundary_table_is_rejected(self):
        path = self.release.root / "data/boundary.csv"
        path.write_bytes(csv_bytes([row for row in csv_rows(path) if row["arm"] != "shuffled"]))
        with self.assertRaisesRegex(ValueError, "Boundary-score reference.*thirst/shuffled"):
            boundary(self.release)

    def test_contrast_scene_without_paired_rows_is_rejected(self):
        self.write_contrast("hunger", "intact versus all-zero")
        with self.assertRaisesRegex(
            ValueError,
            r"Boundary contrast intact versus all-zero names scene hunger with no paired rows",
        ):
            boundary(self.release)

    def test_contrast_label_without_the_expected_prefix_is_rejected(self):
        self.write_contrast("thirst", "hunger versus all-zero")
        with self.assertRaisesRegex(ValueError, "Unexpected boundary-contrast label"):
            boundary(self.release)

    def test_contrast_label_with_unknown_control_arm_is_rejected(self):
        self.write_contrast("thirst", "intact versus mystery")
        with self.assertRaisesRegex(ValueError, "Unexpected boundary-contrast label"):
            boundary(self.release)

    def test_matching_contrast_still_passes(self):
        self.write_contrast("thirst", "intact versus all-zero")
        report = boundary(self.release)
        self.assertEqual(
            report["paired_changes"]["thirst/all-zero"],
            {"n": 1, "change_in_mean_contrast": "0.0"},
        )

    def test_published_boundary_tables_pass_validation(self):
        report = boundary(Release())
        self.assertEqual(report["direction"], "native minus recorded")
        self.assertTrue(report["grouped"])
        self.assertTrue(report["paired_changes"])


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {
                "seed_index": str(seed),
                "arm": arm,
                "training_decisions": "48",
                "training_ticks": "72",
                "actor_steps": "8",
                "critic_steps": "64",
                "batch_decisions": "12,12,12,12",
                "batch_ticks": "16,19,19,18",
                "batch_actor_steps": "2,2,2,2",
                "batch_critic_steps": "16,16,16,16",
            }
            for seed in (1, 2)
            for arm in ("all-zero", "intact", "shuffled")
        ]
        self.release = SimpleNamespace(
            spec={
                "stress": {"seeds": 2},
                "budgets": {"decisions": 48, "actor_steps": 8, "critic_steps": 64},
            },
            rows=self.rows_for,
        )

    def rows_for(self, key):
        self.assertEqual(key, "budgets")
        return self.rows

    def test_configured_budget_matches_recorded_counts(self):
        report = budgets(self.release)
        self.assertEqual(report["models"], 6)
        self.assertEqual(report["batches"], 24)
        self.assertEqual(
            report["recorded_per_model"],
            [{"decisions": 48, "actor_steps": 8, "critic_steps": 64}],
        )

    def test_uniformly_reduced_counts_are_rejected(self):
        for row in self.rows:
            row.update(
                training_decisions="40",
                actor_steps="4",
                critic_steps="60",
                batch_decisions="10,10,10,10",
                batch_actor_steps="1,1,1,1",
                batch_critic_steps="15,15,15,15",
            )
        with self.assertRaisesRegex(ValueError, "differs from the configured"):
            budgets(self.release)

    def test_single_model_off_the_configured_budget_is_rejected(self):
        self.rows[0].update(
            training_decisions="36",
            actor_steps="6",
            critic_steps="48",
            batch_decisions="9,9,9,9",
            batch_actor_steps="6,0,0,0",
            batch_critic_steps="12,12,12,12",
        )
        with self.assertRaisesRegex(ValueError, "differs from the configured"):
            budgets(self.release)

    def test_empty_batch_entry_is_rejected(self):
        self.rows[0]["batch_decisions"] = "12,,12,12"
        with self.assertRaisesRegex(
            ValueError, r"Non-integer batch entry in batch_decisions for model 1/all-zero\."
        ):
            budgets(self.release)

    def test_empty_total_field_is_rejected(self):
        self.rows[0]["training_decisions"] = ""
        with self.assertRaisesRegex(
            ValueError, r"Non-integer training_decisions value for model 1/all-zero\."
        ):
            budgets(self.release)

    def test_missing_batch_field_is_rejected(self):
        self.rows[0]["batch_critic_steps"] = None
        with self.assertRaisesRegex(
            ValueError, r"Missing batch_critic_steps value for model 1/all-zero\."
        ):
            budgets(self.release)

    def test_negative_batch_entry_with_matching_sum_is_rejected(self):
        cases = (
            ("batch_decisions", "-1,13,12,24"),
            ("batch_ticks", "-1,17,19,37"),
            ("batch_actor_steps", "-1,5,2,2"),
            ("batch_critic_steps", "-1,17,16,32"),
        )
        for field, value in cases:
            rows = [dict(r) for r in self.rows]
            rows[0][field] = value
            release = SimpleNamespace(spec=self.release.spec, rows=lambda _k, r=rows: r)
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    ValueError, rf"Negative batch entry in {field} for model 1/all-zero\."
                ):
                    budgets(release)

    def test_zero_batch_entries_are_allowed(self):
        self.rows[0]["batch_actor_steps"] = "0,8,0,0"
        report = budgets(self.release)
        self.assertEqual(report["models"], 6)

    def test_shipped_table_matches_the_configured_budget(self):
        report = budgets(Release())
        self.assertEqual(report["models"], 96)
        self.assertEqual(
            report["recorded_per_model"],
            [{"decisions": 48, "actor_steps": 8, "critic_steps": 64}],
        )


class H5AccessTests(unittest.TestCase):
    def setUp(self):
        self.release = Release()
        rows = self.release.rows("h5_manifest")
        self.full = {r["sha256"] for r in rows}
        self.stress = {r["sha256"] for r in rows if r["stress_record"] == "True"}

    def test_missing_full_recordings_point_to_manifest_and_download_guide(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError) as error:
                locate_h5(self.release, Path(directory), stress_only=False)
        message = str(error.exception)
        self.assertIn("Missing 182 checksum-verified recordings", message)
        self.assertIn(min(self.full), message)
        self.assertIn("data/h5_manifest.csv", message)
        self.assertIn("docs/data-access.md", message)
        self.assertNotIn("access-request", message)

    def test_missing_stress_recordings_point_to_subset_inventory(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError) as error:
                locate_h5(self.release, Path(directory), stress_only=True)
        message = str(error.exception)
        self.assertIn("Missing 19 checksum-verified recordings", message)
        self.assertIn(min(self.stress), message)
        self.assertIn("access-request", message)

    def test_access_request_lists_exactly_the_stress_recordings(self):
        self.assertEqual(len(self.stress), 19)
        self.assertCountEqual(request(self.release)["recordings"], self.stress)

    def test_raw_windows_rejects_fewer_than_two_roi_channels(self):
        stub_modules = {}
        for mod in ("h5py", "numpy"):
            if mod not in sys.modules:
                stub_modules[mod] = SimpleNamespace()
        for roi_rows in ([], [{"channel": "1", "electrode": "10"}]):
            release = SimpleNamespace(rows=lambda key, r=roi_rows: r if key == "roi" else [])
            with (
                self.subTest(channels=len(roi_rows)),
                patch.dict(sys.modules, stub_modules),
                patch("src.access.locate_h5", return_value={}),
                self.assertRaisesRegex(ValueError, "at least two channels"),
            ):
                raw_windows(release, Path("."))


class InputIntegrityTests(unittest.TestCase):
    def test_check_inputs_rejects_corrupted_pin(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            config = root / "study.yaml"
            config.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
            source = root / "data" / "toy.csv"
            source.write_bytes(b"count\n1\n")
            pins = {"data/toy.csv": sha256(source)}
            (root / "data" / "input_hashes.json").write_text(json.dumps(pins), encoding="utf-8")
            release = Release(root=root, config=config.name)
            release.check_inputs()

            source.write_bytes(b"count\n2\n")
            with self.assertRaisesRegex(ValueError, r"Input missing or changed: data/toy\.csv"):
                release.check_inputs()

    def test_release_keeps_original_config_bytes_after_an_edit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            (root / "data/input_hashes.json").write_bytes(b"{}")
            config = root / "local.yaml"
            original = b'{ "schema_version": 1 }\r\n'
            config.write_bytes(original)
            release = Release(root, config.name)
            release.check_inputs()

            config.write_bytes(b"{}")
            self.assertEqual(release.spec, {"schema_version": 1})
            self.assertEqual(release.config_bytes, original)

    def test_pinned_config_must_match_both_parsed_bytes_and_disk(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data").mkdir()
            config = root / "study.yaml"
            original = b'{"schema_version": 1}\n'
            edited = original + b"\n"
            pins = {config.name: hashlib.sha256(original).hexdigest()}
            (root / "data/input_hashes.json").write_text(json.dumps(pins), encoding="utf-8")

            for parsed, on_disk in ((edited, original), (original, edited)):
                with self.subTest(parsed=parsed):
                    config.write_bytes(parsed)
                    release = Release(root, config.name)
                    config.write_bytes(on_disk)
                    with self.assertRaisesRegex(ValueError, r"changed: study\.yaml"):
                        release.check_inputs()

    def test_archive_rejects_a_same_size_zip_with_a_different_hash(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "expected.zip"
            supplied = root / "supplied.zip"
            member = "model.py"
            for path, body in ((expected, "value = 1\n"), (supplied, "value = 2\n")):
                with ZipFile(path, "w") as archive:
                    archive.writestr(member, body)
            self.assertEqual(expected.stat().st_size, supplied.stat().st_size)
            release = SimpleNamespace(
                spec={
                    "archived_model_code": {
                        "bytes": expected.stat().st_size,
                        "sha256": sha256(expected),
                    }
                }
            )
            destination = root / "output"
            destination.mkdir()

            with self.assertRaisesRegex(ValueError, "size and SHA-256"):
                archive_code(release, supplied, destination)
            self.assertEqual(list(destination.iterdir()), [])

            public_body = b"value = 2\n"
            release.spec["public_receipt_archive"] = {
                "bytes": supplied.stat().st_size,
                "sha256": sha256(supplied),
                "members": {member: hashlib.sha256(public_body).hexdigest()},
            }
            report = archive_code(release, supplied, destination)
            self.assertEqual(report["archive_sha256"], sha256(supplied))
            self.assertEqual((destination / "archived-code" / member).read_bytes(), public_body)


class AuditChainTests(unittest.TestCase):
    def _window_row(self, window_id):
        return {
            "phase": "heldout",
            "diagnostic_window_id": str(window_id),
            "spike_event_sha256": f"events-{window_id}",
            "standardized_vector": json.dumps([0.1, 0.2]),
            "feature_vector": json.dumps([1.0, 2.0]),
        }

    def _design_window(self, window_id):
        return {
            "index": window_id,
            "events_sha": f"events-{window_id}",
            "normalized": [0.1, 0.2],
            "features": [1.0, 2.0],
        }

    def _run_audit(self, window_ids, design_ids, horizon, design_fields=None, files=None):
        rows = [self._window_row(window_id) for window_id in window_ids]
        design = {
            "windows": [self._design_window(window_id) for window_id in design_ids],
            "horizon": horizon,
            "shuffle": {},
            **(design_fields or {}),
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "archive.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("stress/design.json", json.dumps(design))
                for name, text in (files or {}).items():
                    z.writestr(name, text)
            dest = root / "output"
            dest.mkdir()

            def rows_for(key):
                self.assertEqual(key, "windows")
                return rows

            release = SimpleNamespace(rows=rows_for, digest=lambda key: sha256(dest / f"{key}.csv"))
            with (
                patch("src.receipt_chain.verify_archive", return_value={"sha256": "archive"}),
                patch(
                    "src.receipt_chain.raw_windows",
                    side_effect=lambda release, data_dir: {"features": [{"window": "3"}]},
                ),
            ):
                return audit(release, root / "data", archive, dest)

    def _run_episode(self, seed=99, world=1, arm="ordered", **design_fields):
        """Audit one episode whose receipt agrees with its row in episodes.csv."""
        step = {
            "tick": 0,
            "end_tick": 1,
            "window": 3,
            "events": "events-3",
            "features": [0.1, 0.2],
            "r2_contribution": 0,
            "transition_sha": "tr",
            "resource_event": {"tr_sha": "tr", "start": 0, "end": 1, "drink": None, "eat": None},
            "new_cells_at_end": 0,
        }
        game = {
            "world": world,
            "mode": arm,
            "rows": [step],
            "decisions": 1,
            "first_success_tick": {"drink": None, "eat": None},
            "restricted_wait": {"drink": 1, "eat": 1},
            "end_tick": 1,
            "new_cells": 0,
            "survived": 1,
        }
        receipt = {"seed": seed, "scene": "room", "frozen": "state", "game": game}
        design = {
            "training_seeds": [99],
            "worlds": [1],
            "shuffle": {"1": [0]},
            "states": {f"{seed}/{arm}": "state"},
            **design_fields,
        }
        files = {
            "stress/episodes.csv": (
                "seed,world,scene,arm,decisions,cells,survived,end_tick,drank,ate,"
                "drink_wait,eat_wait\n"
                f"{seed},{world},room,{arm},1,0,1,1,0,0,1,1\n"
            ),
            f"stress/games/{seed}/room/{arm}/{world}.json": json.dumps(receipt),
        }
        return self._run_audit([3], [3], 1, design, files)

    def test_missing_design_window_is_a_checked_error(self):
        with self.assertRaisesRegex(
            ValueError, "design window 4 is not among the verified heldout windows"
        ):
            self._run_audit([3, 5], [3, 4], 2)

    def test_duplicate_heldout_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate heldout diagnostic_window_id 3"):
            self._run_audit([3, 3, 5], [3, 5], 2)

    def test_duplicate_and_missing_heldout_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate heldout diagnostic_window_id 3"):
            self._run_audit([3, 3, 5], [3, 4, 5], 3)

    def test_duplicate_design_index_fails_coverage_despite_matching_counts(self):
        with self.assertRaisesRegex(ValueError, "Coverage of evaluation ticks differs"):
            self._run_audit([3, 5], [3, 3], 2)

    def test_extra_heldout_window_fails_coverage(self):
        with self.assertRaisesRegex(ValueError, "Coverage of evaluation ticks differs"):
            self._run_audit([3, 5, 6], [3, 5], 2)

    def test_valid_episode_is_accepted(self):
        self.assertEqual(self._run_episode()["episodes"], 1)

    def test_episode_outside_the_design_is_a_checked_error(self):
        for name, episode, fields in (
            ("99/room/ordered/2", {"world": 2}, {}),
            ("100/room/ordered/1", {"seed": 100}, {}),
            ("99/room/intact/1", {"arm": "intact"}, {}),
            ("99/room/ordered/1", {}, {"states": {}}),
        ):
            with self.subTest(episode=name, **fields):
                with self.assertRaisesRegex(ValueError, f"Episode {name} references a seed"):
                    self._run_episode(**episode, **fields)

    def test_world_without_a_shuffle_is_a_checked_error(self):
        with self.assertRaisesRegex(ValueError, "shuffle does not cover every world"):
            self._run_episode(world=2, arm="shuffled", worlds=[1, 2])


class CroissantMetadataTests(unittest.TestCase):
    def test_distribution_digests_match_local_files(self):
        data = ROOT / "data"
        metadata = read_json(data / "croissant.json")
        for entry in metadata["distribution"]:
            with self.subTest(file_object=entry["@id"]):
                source = (data / entry["contentUrl"]).resolve()
                self.assertTrue(source.is_relative_to(ROOT.resolve()))
                self.assertEqual(entry["sha256"], sha256(source))


class DockerignoreTests(unittest.TestCase):
    def test_excludes_restored_archive_outputs(self):
        entries = {
            line.strip()
            for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        for name in ("downloaded-parts", "restored-archives", "receipts.zip"):
            with self.subTest(entry=name):
                self.assertIn(name, entries)


if __name__ == "__main__":
    unittest.main()
