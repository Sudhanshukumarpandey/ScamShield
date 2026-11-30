from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from split_data import make_splits


class SplitDataTests(TestCase):
    def test_splits_are_deterministic_and_disjoint(self):
        with TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            counts = make_splits(output_dir=first)
            self.assertEqual(counts, make_splits(output_dir=second))

            split_keys = {}
            for name, count in counts.items():
                filename = f"{name}.csv"
                self.assertEqual((first / filename).read_bytes(), (second / filename).read_bytes())
                rows = pd.read_csv(first / filename, keep_default_na=False)
                keys = set(rows["processed_message"])
                self.assertEqual(len(keys), count)
                self.assertNotIn("", keys)
                self.assertEqual(set(rows["label_encoded"]), {0, 1})
                split_keys[name] = keys

            for left, right in combinations(split_keys, 2):
                self.assertFalse(split_keys[left] & split_keys[right], f"{left} overlaps {right}")
