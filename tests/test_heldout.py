import unittest

from src.reproduce import validate_heldout


class HeldoutValidationTests(unittest.TestCase):
    """One-to-one (tick, endpoint) matching of computed rows against the archived table."""

    def archived(self):
        return [
            {"tick": "48", "endpoint": "cells", "delta": "0.5"},
            {"tick": "192", "endpoint": "cells", "delta": "-1.5"},
        ]

    def computed(self):
        return [
            {"tick": 48, "endpoint": "cells", "delta": 0.5},
            {"tick": 192, "endpoint": "cells", "delta": -1.5},
        ]

    def test_reverse_order_still_matches(self):
        validate_heldout(list(reversed(self.computed())), self.archived())

    def test_duplicate_pair_is_rejected(self):
        rows = self.computed()
        rows[1] = dict(rows[0])
        with self.assertRaisesRegex(ValueError, "Incomplete held-out results"):
            validate_heldout(rows, self.archived())

    def test_missing_pair_is_rejected(self):
        rows = self.computed()
        rows.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete held-out results"):
            validate_heldout(rows, self.archived())

    def test_unknown_pair_is_rejected(self):
        rows = self.computed()
        rows[1]["tick"] = 999
        with self.assertRaisesRegex(ValueError, "Incomplete held-out results"):
            validate_heldout(rows, self.archived())

    def test_numerical_mismatch_is_rejected(self):
        rows = self.computed()
        rows[0]["delta"] = 0.6
        with self.assertRaisesRegex(ValueError, "Archived numerical mismatch"):
            validate_heldout(rows, self.archived())


if __name__ == "__main__":
    unittest.main()
