"""Data-free checks for the strict bounds and the synthetic code grid."""

import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_grid import enumerate_levels, predict


class TestGrid(unittest.TestCase):
    def test_strict_intervals(self):
        # With M=1 the shared step is exactly 2/r.
        s = Fraction(1, 255)
        for n in range(1, 401):
            ratio = Fraction(n, 100)
            step = 2 / ratio
            with self.subTest(ratio=ratio):
                levels = enumerate_levels(s, step)
                if ratio < 1:
                    self.assertEqual(predict(s, step), 'erased')
                    self.assertEqual(levels, [])
                elif 1 < ratio < 3:
                    self.assertEqual(predict(s, step), 'one positive level')
                    self.assertEqual(levels, [1])
                else:
                    self.assertEqual(predict(s, step), 'outside strict intervals')

    def test_boundaries_are_not_predictions(self):
        s = Fraction(1, 255)
        # Enumeration uses ties to even. The criterion does not rely on that choice.
        self.assertEqual(enumerate_levels(s, 2), [])
        self.assertEqual(enumerate_levels(s, Fraction(2, 3)), [1, 2])

    def test_headroom_and_invalid_steps(self):
        self.assertEqual(enumerate_levels(1, 1, 126), [1])
        for s, step in [(0, 1), (1, 0), (-1, 1), (1, -1)]:
            with self.assertRaises(ValueError):
                predict(s, step)
            with self.assertRaises(ValueError):
                enumerate_levels(s, step)
        for z in [-129, 127]:
            with self.assertRaises(ValueError):
                enumerate_levels(1, 1, z)


if __name__ == '__main__':
    unittest.main()
