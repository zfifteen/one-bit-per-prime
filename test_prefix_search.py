"""Finite checks of the prefix reader and its normalization constraint."""
import unittest
from itertools import product

from applications.inference.prefix_search import (
    Catalog, ONE, UNIT, minimizer, planes, vector,
)


class PrefixTests(unittest.TestCase):
    def test_box_and_band_against_enumeration(self):
        # All vertices are integral in these scaled units. The first
        # coordinate keeps the small test box close to a sum of one.
        low = (UNIT - 5, 0, 0)
        high = (UNIT - 3, 3, 4)
        points = list(product(*(range(l, h+1) for l, h in zip(low, high))))
        for costs in product(range(-2, 3), repeat=3):
            def dot(x):
                return sum(a*b for a, b in zip(costs, x))
            for eps in (None, 0, 1, 2):
                feasible = [p for p in points if eps is None or abs(sum(p)-UNIT) <= eps]
                answer = minimizer(costs, low, high, eps)
                self.assertIn(answer, feasible)
                self.assertEqual(dot(answer), min(map(dot, feasible)))

    def test_all_suffixes_and_ties(self):
        # Four successive words starting at 0.25. Requiring a first check
        # at bit 30 lets us enumerate all prefixes and completions.
        values = range(0x3E800000, 0x3E800004)
        rows = list(product(values, repeat=2))
        for records in [(rows[0], rows[5], rows[-1]), (rows[15], rows[3], rows[4]),
                        (rows[9], rows[9], rows[4])]:
            catalog = Catalog(records)
            targets = {q: catalog.nearest(vector(q)) for q in rows}
            for q in rows:
                result = catalog.search(planes(q), first=30)
                self.assertEqual(result.index, targets[q])
                for d in (30, 31, 32):
                    outcomes = {targets[p] for p in rows if all(
                        a >> (32-d) == b >> (32-d) for a, b in zip(q, p))}
                    if len(outcomes) == 1:
                        self.assertEqual(result.depth, d)
                        break

    def test_stream_stops_without_reading_suffix(self):
        catalog = Catalog([(0, ONE), (ONE, 0)])
        def limited():
            yield from list(planes((ONE, 0)))[:8]
            raise AssertionError("Read beyond plane eight")
        for eps in (0, None):
            r = catalog.search(limited(), eps)
            self.assertEqual((r.index, r.depth), (1, 8))

    def test_sum_can_force_a_decision_earlier(self):
        # A tiny upper bound on the second coordinate and an exact sum
        # force the first component close enough to 1 to decide sooner.
        catalog = Catalog([(0x3F700000, 0), (ONE, 0)])
        q = (ONE, 0)
        self.assertLess(catalog.search(planes(q), 0).depth,
                        catalog.search(planes(q)).depth)

    def test_reject_inconsistent_prefix(self):
        catalog = Catalog([(0, ONE), (ONE, 0)])
        with self.assertRaises(ValueError):
            catalog.search(planes((0, 0)), 0)
        with self.assertRaises(ValueError):
            catalog.search(iter([]))
        with self.assertRaises(ValueError):
            Catalog([(ONE,), (ONE, 0)])


if __name__ == "__main__":
    unittest.main()
