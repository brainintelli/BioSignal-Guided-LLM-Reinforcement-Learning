import unittest
from types import SimpleNamespace

from src.files import Release, read_json
from src.reproduce import matches

try:
    import numpy  # noqa: F401
except ImportError:
    numpy = None

try:
    import threadpoolctl  # noqa: F401
except ImportError:
    threadpoolctl = None

if numpy is not None:
    from src.intervals import cross_chip, grouped, heldout, score, stimulation, stress
else:
    cross_chip = grouped = heldout = score = stimulation = stress = None

SPEC = {
    "bootstrap_seed": 7,
    "decisions": 1,
    "discount_per_tick": 1.0,
    "draws": 50,
    "reward_per_tick": 0.01,
    "seeds": 1,
    "maps": 2,
}


def make_release(rows, spec=SPEC):
    return SimpleNamespace(
        spec={"score": spec}, rows=lambda key: rows if key == "score" else []
    )


def score_row(arm, seed, map_index, r1, end_tick=1):
    return {
        "arm": arm,
        "seed_index": str(seed),
        "map_index": str(map_index),
        "start_tick": "0",
        "end_tick": str(end_tick),
        "action": "move",
        "r1": str(r1),
    }


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.score")
class ScoreTests(unittest.TestCase):
    def test_zero_total_reports_none_living_pct(self):
        rows = [score_row(arm, 1, 1, 0.4) for arm in ("all-zero", "intact", "unstimulated")]
        result = score(make_release(rows, {**SPEC, "maps": 1}))
        for arm in ("intact", "unstimulated"):
            with self.subTest(arm=arm):
                self.assertEqual(result[arm]["total"], 0.0)
                self.assertEqual(result[arm]["living"], 0.0)
                self.assertIsNone(result[arm]["living_pct"])

    def test_nonzero_total_still_reports_living_pct(self):
        rows = [
            score_row("all-zero", 1, 1, 0.0, end_tick=1),
            score_row("intact", 1, 1, 1.0, end_tick=2),
            score_row("unstimulated", 1, 1, 0.0, end_tick=1),
        ]
        result = score(make_release(rows, {**SPEC, "maps": 1}))
        self.assertAlmostEqual(result["intact"]["total"], 1.0)
        self.assertAlmostEqual(result["intact"]["living"], 0.01)
        self.assertAlmostEqual(result["intact"]["living_pct"], 1.0)
        self.assertIsNone(result["unstimulated"]["living_pct"])

    def test_empty_score_table_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            score(make_release([]))

    def test_missing_arm_seed_map_cell_is_rejected(self):
        rows = [
            score_row("all-zero", 1, 1, 0.0),
            score_row("intact", 1, 1, 1.0),
            score_row("unstimulated", 1, 1, 1.0),
            score_row("intact", 1, 2, 1.0),
        ]
        with self.assertRaisesRegex(ValueError, "2 of 6 missing"):
            score(make_release(rows))

    def test_table_restricted_to_part_of_the_grid_is_rejected(self):
        rows = [
            score_row(arm, 1, m, 0.0)
            for arm in ("all-zero", "intact", "unstimulated")
            for m in (1, 2)
        ]
        with self.assertRaisesRegex(ValueError, "18 of 24 missing"):
            score(make_release(rows, {**SPEC, "seeds": 2, "maps": 4}))

    def test_index_outside_the_configured_grid_is_rejected(self):
        rows = [score_row(arm, 3, 1, 0.0) for arm in ("all-zero", "intact", "unstimulated")]
        with self.assertRaisesRegex(ValueError, "outside the configured seed or map range"):
            score(make_release(rows, {**SPEC, "seeds": 2, "maps": 2}))

    def test_row_order_does_not_matter(self):
        def rows():
            return [
                {**score_row(arm, s, m, 0.5 * (s + m), end_tick=t + 1), "start_tick": str(t)}
                for arm in ("all-zero", "intact", "unstimulated")
                for s in (1, 2)
                for m in (1, 2)
                for t in (0, 1, 2)
            ]

        ordered = rows()
        spec = {**SPEC, "decisions": 3, "seeds": 2, "maps": 2}
        # Sorted by tick across games: every game's rows are interleaved.
        interleaved = sorted(ordered, key=lambda r: (r["start_tick"], r["arm"]))
        self.assertEqual(score(make_release(interleaved, spec)), score(make_release(ordered, spec)))
        self.assertEqual(score(make_release(ordered[::-1], spec)), score(make_release(ordered, spec)))

    def test_noncontiguous_game_is_rejected(self):
        rows = [
            {
                **score_row(arm, 1, m, 0.0, end_tick=end),
                "start_tick": str(start),
            }
            for arm in ("all-zero", "intact", "unstimulated")
            for m in (1, 2)
            for start, end in ((0, 1), (2, 3))
        ]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            score(make_release(rows))

    def test_game_not_starting_at_tick_zero_is_rejected(self):
        rows = [
            {**score_row(arm, 1, m, 0.0, end_tick=2), "start_tick": "1"}
            for arm in ("all-zero", "intact", "unstimulated")
            for m in (1, 2)
        ]
        with self.assertRaisesRegex(ValueError, "contiguous"):
            score(make_release(rows))

    def test_overlapping_steps_are_rejected(self):
        for intervals in (((0, 2), (1, 3)), ((0, 1), (0, 1))):
            rows = [
                {**score_row(arm, 1, m, 0.0, end_tick=end), "start_tick": str(start)}
                for arm in ("all-zero", "intact", "unstimulated")
                for m in (1, 2)
                for start, end in intervals
            ]
            with self.subTest(intervals=intervals), self.assertRaisesRegex(ValueError, "contiguous"):
                score(make_release(rows))

    def test_out_of_range_key_is_reported_before_trajectory(self):
        rows = [
            score_row("all-zero", 1, 1, 0.0),
            score_row("intact", 1, 1, 1.0),
            score_row("unstimulated", 1, 1, 1.0),
            {**score_row("intact", 3, 1, 1.0), "start_tick": "0"},
            {**score_row("intact", 3, 1, 1.0), "start_tick": "0"},
        ]
        with self.assertRaisesRegex(ValueError, "outside the configured seed or map range"):
            score(make_release(rows, {**SPEC, "seeds": 2, "maps": 2}))

    def test_unexpected_arm_is_rejected(self):
        rows = [
            score_row("all-zero", 1, 1, 0.0),
            score_row("intact", 1, 1, 1.0),
            score_row("unstimulated", 1, 1, 1.0),
            score_row("all-zero", 1, 2, 0.0),
            score_row("intact", 1, 2, 1.0),
            score_row("unstimulated", 1, 2, 1.0),
            score_row("mystery", 1, 2, 1.0),
        ]
        with self.assertRaisesRegex(ValueError, "1 unexpected"):
            score(make_release(rows))

    def test_trajectory_with_wrong_decision_count_is_rejected(self):
        for step_count in (1, 3):
            rows = [
                {**score_row(arm, 1, m, 0.0, end_tick=t + 1), "start_tick": str(t)}
                for arm in ("all-zero", "intact", "unstimulated")
                for m in (1, 2)
                for t in range(step_count)
            ]
            with self.subTest(step_count=step_count):
                with self.assertRaisesRegex(
                    ValueError, rf"must contain 2 decisions; got {step_count}"
                ):
                    score(make_release(rows, {**SPEC, "decisions": 2}))

    def test_variable_end_ticks_with_configured_decisions_are_accepted(self):
        rows = [
            {**score_row("all-zero", 1, 1, 0.0, end_tick=1), "start_tick": "0"},
            {**score_row("all-zero", 1, 1, 0.0, end_tick=2), "start_tick": "1"},
            {**score_row("intact", 1, 1, 0.5, end_tick=3), "start_tick": "0"},
            {**score_row("intact", 1, 1, 0.5, end_tick=5), "start_tick": "3"},
            {**score_row("unstimulated", 1, 1, 0.0, end_tick=2), "start_tick": "0"},
            {**score_row("unstimulated", 1, 1, 0.0, end_tick=3), "start_tick": "2"},
        ]
        result = score(make_release(rows, {**SPEC, "decisions": 2, "maps": 1}))
        self.assertAlmostEqual(result["intact"]["mean_ticks"], 3.0)
        self.assertAlmostEqual(result["unstimulated"]["mean_ticks"], 1.0)

    def test_shipped_score_table_matches_archived_report(self):
        release = Release()
        expected = read_json(release.root / "results/score.json")
        matches(score(release), expected)


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.stress")
class StressTests(unittest.TestCase):
    SPEC = {
        "seeds": 1,
        "maps": 1,
        "draws": 5,
        "bootstrap_seed": 7,
        "primary_family": 1,
        "secondary_family": 1,
        "favorable_seed_threshold": 1,
    }

    def run_stress(self, extra=()):
        measures = dict.fromkeys(("cells", "survived", "drink_wait", "eat_wait"), "1")
        rows = [
            dict(measures, scene=scene, arm=arm, seed_index="1", map_index="1")
            for scene in ("low_health", "thirst", "hunger")
            for arm in ("intact", "all-zero", "shuffled")
        ]
        rows += [dict(rows[0], **labels) for labels in extra]
        return stress(SimpleNamespace(spec={"stress": self.SPEC}, rows=lambda key: rows))

    @unittest.skipIf(
        threadpoolctl is None, "threadpoolctl is required to run crossed() in src.intervals.stress"
    )
    def test_known_scenes_and_arms_are_accepted(self):
        self.assertIn("low_health/cells/shuffled", self.run_stress())

    def test_unexpected_scene_or_arm_is_rejected(self):
        for labels, reported in (
            ({"scene": "cold"}, "cold/intact"),
            ({"arm": "sham"}, "low_health/sham"),
        ):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, reported):
                self.run_stress([labels])


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.grouped")
class GroupedTests(unittest.TestCase):
    def test_duplicate_pair_is_rejected_whichever_order_nan_comes(self):
        pair = dict(arm="intact", seed_index="1", map_index="1")
        for rows in (
            [dict(pair, x="nan"), dict(pair, x="7")],
            [dict(pair, x="7"), dict(pair, x="nan")],
        ):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "Duplicate"):
                grouped(rows, "intact", "x", (1, 1))

    def test_lone_nan_is_rejected_as_non_finite(self):
        with self.assertRaisesRegex(ValueError, "Missing or non-finite"):
            grouped([dict(arm="intact", seed_index="1", map_index="1", x="nan")], "intact", "x", (1, 1))

    def test_valid_single_cell_is_returned(self):
        rows = [dict(arm="intact", seed_index="1", map_index="1", x="7")]
        numpy.testing.assert_array_equal(grouped(rows, "intact", "x", (1, 1)), [[7.0]])


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.cross_chip")
class CrossChipTests(unittest.TestCase):
    SPEC = {
        "training_seeds": 2,
        "maps": 2,
        "draws": 20,
        "seeds": {
            "intact/pure-r1/exploration": 101,
            "intact/pure-r1/r1": 92,
            "intact/shuffled/exploration": 103,
            "intact/shuffled/r1": 94,
            "shuffled/pure-r1/exploration": 101,
            "shuffled/pure-r1/r1": 92,
        },
    }

    def rows(self, seeds=(1, 2), maps=(1, 2)):
        return [
            {
                "seed_index": str(s),
                "map_index": str(m),
                "arm": arm,
                "cells": str(s + m),
                "r1": str(0.5 * s),
            }
            for s in seeds
            for m in maps
            for arm in ("intact", "pure-r1", "shuffled")
        ]

    def run_cross_chip(self, rows):
        release = SimpleNamespace(spec={"first_day_22554": self.SPEC}, rows=lambda _k: rows)
        return cross_chip(release)

    def test_complete_configured_grid_is_accepted(self):
        self.assertEqual(len(self.run_cross_chip(self.rows())), 6)

    def test_dropped_map_or_seed_is_rejected(self):
        for label, rows in (
            ("dropped map", self.rows(maps=(1,))),
            ("dropped seed", self.rows(seeds=(1,))),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "Missing or non-finite"):
                    self.run_cross_chip(rows)


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.stimulation")
class StimulationTests(unittest.TestCase):
    SPEC = {
        "18": {
            "training_seeds": 2,
            "maps": 2,
            "draws": 20,
            "quantiles": [0.05, 0.95],
            "seed": 632201,
        }
    }

    def rows(self, seeds=(1, 2), maps=(1, 2)):
        return [
            {
                "day": "18",
                "seed_index": str(s),
                "map_index": str(m),
                "arm": arm,
                "cells": str(s + m),
                "r1": str(0.5 * s),
            }
            for s in seeds
            for m in maps
            for arm in ("all-zero", "intact", "irregular", "regular", "unstimulated")
        ]

    def run_stimulation(self, rows):
        release = SimpleNamespace(spec={"stimulation": self.SPEC}, rows=lambda _k: rows)
        return stimulation(release)

    def test_complete_configured_grid_with_extra_arms_is_accepted(self):
        result = self.run_stimulation(self.rows())
        self.assertEqual(set(result["18"]), {"regular-sham", "irregular-sham"})

    def test_dropped_map_or_seed_is_rejected(self):
        for label, rows in (
            ("dropped map", self.rows(maps=(1,))),
            ("dropped seed", self.rows(seeds=(1,))),
        ):
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, "Missing or non-finite"):
                    self.run_stimulation(rows)


@unittest.skipIf(numpy is None, "numpy is required to exercise src.intervals.heldout")
class HeldoutTests(unittest.TestCase):
    SPEC = {
        "bootstrap_seed": 7,
        "draws": 10,
        "maps": 1,
        "ticks": [48, 192],
        "training_seeds": 1,
    }

    def run_heldout(self, extra=()):
        metrics = dict.fromkeys(
            ("cells", "drink", "eat", "water", "food", "health", "drink_gain", "eat_gain", "death"),
            "1",
        )
        rows = [
            dict(metrics, arm=arm, seed_index="1", map_index="1", heldout="site1", tick=str(tick))
            for tick in (48, 192)
            for arm in ("intact", "shuffled", "pure-r1")
        ]
        rows += [dict(rows[0], **labels) for labels in extra]
        return heldout(SimpleNamespace(spec={"day19": self.SPEC}, rows=lambda _k: rows))

    def test_known_ticks_and_arms_are_accepted(self):
        result = self.run_heldout()
        self.assertEqual(len(result), 18)

    def test_unexpected_arm_or_tick_is_rejected(self):
        for labels, reported in (
            ({"arm": "intact-typo"}, "48/intact-typo"),
            ({"tick": "96"}, "96/intact"),
            ({"tick": "bad"}, "bad/intact"),
        ):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, reported):
                self.run_heldout([labels])


if __name__ == "__main__":
    unittest.main()
