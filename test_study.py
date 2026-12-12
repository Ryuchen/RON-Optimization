import unittest

import numpy as np

from samples import FIXED, PROXY, bounds, load
from study import candidates, lag_median, passes, screen, select, upper_margin, windows


class ExperimentTests(unittest.TestCase):
    def test_calendar_and_target_exclusion(self):
        data = load()
        self.assertNotIn(PROXY, data.tags)
        self.assertTrue(set(FIXED).isdisjoint({0, 1, 9, 10, 11}))
        self.assertTrue((data.step > 0).all())
        ids = []
        for fit, cal, test in windows(len(data.ids)):
            self.assertLess(data.dates[fit][-1], data.dates[cal][0])
            self.assertLess(data.dates[cal][-1], data.dates[test][0])
            self.assertEqual(len(data.ids[cal]), 30)
            ids.extend(data.ids[test])
        self.assertEqual(len(set(ids)), 200)
        self.assertIn(133, ids)

    def test_ranges(self):
        self.assertEqual(bounds("-0.60-（-0.15）"), (-0.6, -0.15))
        with self.assertRaises(ValueError):
            bounds("4-1")

    def test_redundant_features(self):
        x = np.arange(60)
        cols, _ = select(
            np.column_stack([x, -x, np.ones(60), np.full(60, np.nan)]),
            np.column_stack([x, x]),
        )
        self.assertEqual(len(cols), 1)

    def test_no_current_assay(self):
        y = np.arange(60, dtype=float).reshape(-1, 2)
        ref = lag_median(y, slice(10, 11))
        y[10:] = -999
        np.testing.assert_array_equal(lag_median(y, slice(10, 11)), ref)

    def test_strict_cutoff_and_joint_error(self):
        self.assertFalse(passes(np.array([0.7, 4.0]), 1.0))
        self.assertTrue(passes(np.array([0.69, 5.0]), 1.0))
        self.assertFalse(passes(np.array([0.69, 5.01]), 1.0))
        train = np.array([[0, 0], [2, 2]])
        cal = np.tile([1.0, 2.0], (30, 1))
        np.testing.assert_allclose(upper_margin(train, cal, cal * 0), [2, 2])

    def test_candidates(self):
        train = np.array([[4.0, 2.0], [9.0, np.nan]])
        start = np.array([0.0, 0.0])
        step = np.array([0.1, 0.3])
        proposed = candidates(start, start, train, train, step)
        self.assertEqual(len(proposed), 1)
        self.assertTrue((abs(proposed - start) <= step).all())
        self.assertEqual(len(candidates(start, train[1], train, train, step)), 0)

    def test_flat_model_cannot_claim_improvement(self):
        class Flat:
            def predict(self, x):
                return np.tile([0.5, 4.0], (len(x), 1))

        x = np.array([[1.0, 2.0]])
        result, _ = screen(
            Flat(), x, x, x, x + 1, np.ones(2), np.zeros(2), [1.0], [133]
        )
        self.assertEqual(result["nominal"], 1)
        self.assertEqual(result["unchanged_also_passed"], 1)
        self.assertEqual(result["paired"], 0)
        self.assertEqual(result["buffered"], 0)
