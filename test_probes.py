"""Finite checks for the amended technical note. Run python3 -m unittest -v."""
from fractions import Fraction
from itertools import combinations
import unittest

from probes import (
    decode_counts, decode_integer, differences, encode_counts, encode_integer,
    local, pair, probe, row, threshold, unpair,
)


class ProbeTests(unittest.TestCase):
    def test_counterexamples(self):
        # The count of 2 in 2 and 8 is 1 and 3 respectively.
        self.assertEqual(local({0: 1}, parity=True), local({0: 3}, parity=True))
        for k in range(1, 65):
            self.assertEqual(local({2: k}, parity=False), frozenset({2}))
        self.assertEqual(encode_integer(2), {1})
        self.assertEqual(encode_integer(8), {3})

    def test_integer_round_trip(self):
        for n in [*range(4096), 2**120 + 2**64 + 1]:
            self.assertEqual(decode_integer(encode_integer(n)), n)

    def test_pairing_both_ways(self):
        for j in [*range(4096), 10**40]:
            self.assertEqual(pair(*unpair(j)), j)
        for i in range(32):
            for k in range(32):
                self.assertEqual(unpair(pair(i, k)), (i, k))

    def test_counts_both_ways(self):
        for i in range(16):
            for e in range(1, 65):
                data = {i: e, i + 1: 3}
                self.assertEqual(decode_counts(encode_counts(data)), data)
        for mask in range(512):
            word = encode_integer(mask)
            self.assertEqual(encode_counts(decode_counts(word)), word)
        self.assertEqual(encode_counts({0: 0}), frozenset())

    def test_readme_tables(self):
        for n, e, direct, counts, mixed in [
            (12, 2, "001100", "011000", "00111100"),
            (48, 4, "000011", "001100", "00001111"),
        ]:
            word = encode_counts({0: e, 1: 1})
            self.assertEqual(row(encode_integer(n), 6), direct)
            self.assertEqual(row(word, 6), counts)
            self.assertEqual(row(word, 8, mixed=True), mixed)

    def test_rational_cut(self):
        for a, b in [(Fraction(-5, 7), Fraction(-1, 9)),
                     (Fraction(1, 3), Fraction(1, 3) + Fraction(1, 10**100))]:
            self.assertEqual(threshold(a, a), 0)
            self.assertNotEqual(threshold(a, (a + b) / 2), threshold(b, (a + b) / 2))

    def test_recovery_and_complete_blocks(self):
        words = [encode_integer(n) for n in range(32)]
        for word in words:
            for k in range(6):
                self.assertEqual(probe(word, 1 << k), int(k in word))
        for a, b in combinations(words, 2):
            self.assertEqual(differences(a, b, 32), 16)

    def test_all_prefixes(self):
        # Exhaust every nonzero difference of eight-bit words.
        for mask in range(1, 256):
            delta = encode_integer(mask)
            r = min(delta)
            count = 0
            for length in range(1, 514):
                count += probe(delta, length - 1)
                self.assertLessEqual(abs(2 * count - length), 2 ** (r + 1))
                if length % (2 ** (r + 1)) == 0:
                    self.assertEqual(2 * count, length)

    def test_no_uniform_deadline(self):
        for m in range(10):
            self.assertEqual(differences(frozenset(), frozenset({m}), 2**m), 0)
            self.assertEqual(differences(frozenset(), frozenset({m}), 2**m + 1), 1)


if __name__ == "__main__":
    unittest.main()
