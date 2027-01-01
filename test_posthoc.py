"""Independent checks for the post-hoc comparison track. No model dependencies."""
from fractions import Fraction
from itertools import product
from random import Random
import struct
import unittest

from applications.inference.posthoc import depths, order_key, rank, scaled, squared, top_set


def value(word):
    return struct.unpack(">f", word.to_bytes(4, "big"))[0]


class PostHocTests(unittest.TestCase):
    def test_finite_range(self):
        rng = Random(20270101)
        sample = [0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x00800000,
                  0x7F7FFFFF, 0xFF7FFFFF, 0xBF800000, 0x3F800000]
        for _ in range(10000):
            w = rng.getrandbits(32)
            if (w & 0x7F800000) != 0x7F800000:
                sample.append(w)
        expected = sorted(range(len(sample)), key=lambda i: value(sample[i]), reverse=True)
        self.assertEqual(rank(sample), expected)
        for w in sample:
            self.assertEqual(Fraction(scaled(w), 1 << 149), Fraction(value(w)))

    def test_prefix_partition(self):
        # Include adjacent representable values and both signs of zero.
        alphabet = [0xBF800000, 0x80000000, 0, 0x3F800000, 0x3F800001]
        for row in product(alphabet, repeat=4):
            order = sorted(range(4), key=lambda i: value(row[i]), reverse=True)
            for k in range(1, 5):
                selected, used = top_set(row, k)
                self.assertEqual(selected, set(order[:k]))
                self.assertEqual(used, depths(row, k)[0])
        self.assertEqual(top_set([0x3F800000, 0x3F800001], 1), ({1}, 32))
        self.assertEqual(rank([0x80000000, 0]), [0, 1])
        self.assertEqual(rank([0, 0x80000000]), [0, 1])

    def test_exact_distance_can_differ_from_rounded(self):
        # With query (0,0), A=(1,2^-149) and B=(1,0) tie after float64 rounding.
        one = 0x3F800000
        a, b = (scaled(one), scaled(1)), (scaled(one), 0)
        self.assertEqual(value(one)**2 + value(1)**2, value(one)**2)
        self.assertEqual(squared(a, (0, 0)) - squared(b, (0, 0)), 1)

    def test_hamming_reversal(self):
        # 2 is nearer to 1 than 4, but 4 shares more bits with 1.
        q, a, b = 0x3F800000, 0x40000000, 0x40800000
        self.assertLess(abs(value(q) - value(a)), abs(value(q) - value(b)))
        self.assertGreater((q ^ a).bit_count(), (q ^ b).bit_count())

    def test_rejections(self):
        for word in [-1, 2**32, 1.0, 0x7F800000, 0xFF800000, 0x7FC00001]:
            for fn in [scaled, order_key]:
                with self.assertRaises(ValueError):
                    fn(word)
        with self.assertRaises(ValueError):
            squared((1,), (1, 2))
        with self.assertRaises(ValueError):
            rank([])
        for k in [0, 3]:
            with self.assertRaises(ValueError):
                top_set([0, 1], k)


if __name__ == "__main__":
    unittest.main()
