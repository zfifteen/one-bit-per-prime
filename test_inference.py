"""Exhaustive small-domain checks for the inference research track."""
from collections import defaultdict
from itertools import combinations, product
import unittest

from applications.inference.digits import (
    DIGITS, certified, classify, planes, reference, samples,
)


class InferenceTests(unittest.TestCase):
    def test_exact_stopping_rule(self):
        # Each prefix group contains *every* possible suffix. Its winners tell
        # us when a decision is forced independently of the certificate.
        for size in range(1, 5):
            for masks in combinations(range(4), size):
                outcomes = defaultdict(set)
                for reading in product(range(8), repeat=2):
                    target = reference(reading, masks, 3)
                    bits = tuple(planes(reading, 3))
                    self.assertEqual(classify(iter(bits), masks, 3, early=False),
                                     (target, 3))
                    for used in range(4):
                        outcomes[bits[:used]].add(target)
                for prefix, winners in outcomes.items():
                    costs = [sum((p ^ m).bit_count() << (2 - i)
                                 for i, p in enumerate(prefix)) for m in masks]
                    forced = next(iter(winners)) if len(winners) == 1 else None
                    self.assertEqual(certified(costs, masks, (1 << (3 - len(prefix))) - 1),
                                     forced, (masks, prefix, winners))
                    if len(prefix) == 3:
                        first = next(t for t in range(4) if len(outcomes[prefix[:t]]) == 1)
                        self.assertEqual(classify(iter(prefix), masks, 3), (forced, first))

    def test_no_extra_reads(self):
        # The stream ends after the first plane. Asking for another would fail.
        for i, mask in enumerate(DIGITS):
            self.assertEqual(classify(iter([mask]), DIGITS, 8), (i, 1))
        self.assertEqual(classify(iter([]), (7, 7), 8), (0, 0))

    def test_tie_rule(self):
        self.assertIsNone(certified([2, 0], (0, 3), 1))
        self.assertEqual(certified([0, 2], (0, 3), 1), 0)
        for name, x in samples():
            if name == "boundary":
                self.assertEqual(reference(x, DIGITS, 8), 1)
                self.assertEqual(classify(planes(x, 8), DIGITS, 8), (1, 8))

    def test_malformed_inputs(self):
        for bad in [(), (256,), (-1,), (0.0,)]:
            with self.assertRaises(ValueError):
                list(planes(bad, 8))
        for stream, masks, width in [([], (1, 2), 8), ([1], (), 8),
                                     ([-1], (0, 1), 2), ([1], (1,), 0)]:
            with self.assertRaises(ValueError):
                classify(iter(stream), masks, width)

    def test_plain_hamming_can_reverse_ranking(self):
        # Query 3 is closer to 4 than 1 on the line. Binary Hamming reverses it.
        self.assertLess(abs(3 - 4), abs(3 - 1))
        self.assertGreater((3 ^ 4).bit_count(), (3 ^ 1).bit_count())


if __name__ == "__main__":
    unittest.main()
