"""PNN/1 conformance vectors, adverse inputs and independent exact checks."""
import random
import struct
import unittest
from fractions import Fraction
from itertools import product

if __package__:
    from . import pnn
else:
    import pnn


class Stream:
    """Force single-byte reads even when the receiver asks for more."""
    def __init__(self, data):
        self.data = data
        self.out = bytearray()

    def recv(self, n):
        chunk = self.data[:min(n, 1)]
        self.data = self.data[len(chunk):]
        return chunk

    def sendall(self, buf):
        self.out.extend(buf)


ONE, HALF = 0x3f800000, 0x3f000000
ROWS = [(ONE, 0), (0, ONE), (HALF, HALF)]


def fraction(w):
    return Fraction(struct.unpack("!f", w.to_bytes(4, "big"))[0])


def oracle(q, rows):
    return min(range(len(rows)), key=lambda i: sum(
        (fraction(a) - fraction(b))**2 for a, b in zip(q, rows[i], strict=True)))


def replay(q, rows, mode, k):
    """Capture sender messages, replay against receiver and verify both directions."""
    index = oracle(q, rows)
    reply = pnn.MATCH + index.to_bytes(4, "big")
    for more in (False, True):
        client = Stream((pnn.MORE if more else b"") + reply)
        result = pnn.query(client, q, mode, k)
        server = Stream(bytes(client.out))
        try:
            actual = pnn.Catalog(rows).serve_one(server)
        except EOFError:
            if more or server.out != pnn.MORE:
                raise
            continue
        if actual != index or result.index != index or server.data or client.data:
            raise AssertionError("reply or framing mismatch")
        if server.out != (pnn.MORE if more else b"") + reply:
            raise AssertionError("wrong response bytes")
        if len(client.out) != result.sent or len(server.out) != result.received:
            raise AssertionError("wrong byte counts")
        return result
    raise AssertionError("no final result")


class Compliance(unittest.TestCase):
    def test_published_wire_vectors(self):
        for mode, k, tx, rx in [
            (pnn.FULL, 32, '102000023f0000003f000000', '1800000002'),
            (pnn.SUM, 14, '120e00023f00fc00', '1800000002'),
            (pnn.SUM, 3, '12030002241af8000007c0000000', '191800000002'),
        ]:
            client = Stream(bytes.fromhex(rx))
            result = pnn.query(client, ROWS[2], mode, k)
            self.assertEqual(client.out.hex(), tx)
            self.assertEqual(result.index, 2)
            server = Stream(bytes.fromhex(tx))
            self.assertEqual(pnn.Catalog(ROWS).serve_one(server), 2)
            self.assertEqual(server.out.hex(), rx)

    def test_enum_prefix_depths(self):
        # All legal depths, including split bytes and a tied catalog.
        for k in range(1, 32):
            for row in ROWS:
                for mode in (pnn.BOX, pnn.SUM):
                    replay(row, ROWS + [row], mode, k)

    def test_random_probabilities(self):
        rng = random.Random(91)
        for d in (2, 3, 9, 32):
            def sample():
                parts = sorted([0, 256] + [rng.randrange(257) for _ in range(d-1)])
                return tuple(int.from_bytes(struct.pack('!f', (b-a)/256), 'big')
                             for a, b in zip(parts, parts[1:]))
            rows = [sample() for _ in range(8)]
            for _ in range(20):
                q = sample()
                for mode, k in [(pnn.FULL, 32), (pnn.SUM, 14), (pnn.OMIT, 0), (pnn.BOX, 13)]:
                    replay(q, rows, mode, k)

    def test_minimum(self):
        lo = (pnn.UNIT-5, 0, 0)
        hi = (pnn.UNIT-3, 3, 4)
        # Translate a tiny enumerable problem to the lower sum boundary.
        lo = (lo[0]-pnn.TOL, 0, 0)
        hi = (hi[0]-pnn.TOL, 3, 4)
        for constrained in [True, False]:
            points = [x for x in product(*(range(a,b+1) for a,b in zip(lo,hi)))
                      if not constrained or abs(sum(x)-pnn.UNIT) <= pnn.TOL]
            for costs in product(range(-2, 3), repeat=3):
                expected = min(sum(a*b for a,b in zip(costs, x)) for x in points)
                self.assertEqual(pnn._minimum(costs, lo, hi, constrained), expected)

    def test_invalid_sum_bypasses(self):
        for mode, k in [(pnn.SUM, 12), (pnn.OMIT, 0)]:
            self.assertEqual(replay((0,0), ROWS, mode, k).mode, pnn.FULL)
            self.assertEqual(replay((ONE, 0x35800000), ROWS, mode, k).mode, mode)
            self.assertEqual(replay((ONE, 0x35800001), ROWS, mode, k).mode, pnn.FULL)

    def test_exact_ties_and_close_values(self):
        self.assertTrue(replay((HALF, HALF), ROWS[:2], pnn.SUM, 14).refined)
        replay((1,), [(2,), (0,)], pnn.BOX, 31)
        replay((1,), [(0,), (1,)], pnn.BOX, 31)
        replay((ONE, 1), [(ONE, 0), (ONE, 1)], pnn.SUM, 10)

    def test_radius_cutoff_keeps_ties(self):
        # Subnormal words are integer steps in the smallest unit. At x=0,
        # the rival at 2 lies exactly at the 2R cutoff. At x=1 it ties.
        for rows, expected in [([(2,), (0,)], None), ([(0,), (2,)], 0)]:
            self.assertEqual(pnn.Catalog(rows)._certify((0,), (1,), False), expected)
        # Full precision must survive subtraction of large, nearly equal norms.
        data = pnn.Catalog([(ONE, 1), (ONE, 0), (ONE, 2)])
        self.assertEqual(list(data._distances((pnn.UNIT, 0))), [1, 0, 4])

    def test_screen_matches_unscreened_certificate(self):
        rng = random.Random(451)
        for _ in range(300):
            d = rng.randrange(2, 9)
            def sample():
                cuts = sorted([0, 256] + [rng.randrange(257) for _ in range(d-1)])
                return tuple(int.from_bytes(struct.pack('!f', (b-a)/256), 'big')
                             for a, b in zip(cuts, cuts[1:]))
            q = sample()
            rows = [sample() for _ in range(10)]
            catalog = pnn.Catalog(rows + [rows[0]])
            mask = (1 << rng.randrange(32)) - 1
            lo = tuple(pnn.units(w & ~mask) for w in q)
            hi = tuple(pnn.units(min(ONE, w | mask)) for w in q)
            for band in (False, True):
                x = pnn._point(lo, hi, band)
                costs = [sum((u-v)**2 for u, v in zip(row, x)) for row in catalog.rows]
                self.assertEqual(list(catalog._distances(x)), costs)
                a = costs.index(min(costs))
                answer = a
                for b, row in enumerate(catalog.rows):
                    if a == b:
                        continue
                    c = tuple(u-v for u, v in zip(catalog.rows[a], row))
                    gap = catalog.norms[b] - catalog.norms[a] + 2*pnn._minimum(c, lo, hi, band)
                    if gap < 0 or (gap == 0 and b < a):
                        answer = None
                        break
                self.assertEqual(catalog._certify(lo, hi, band), answer)

    def test_bad_wire(self):
        catalog = pnn.Catalog(ROWS)
        for tx in ['220e0002', '12200002', '120e0000', '120e0003',
                   '120e00023f00fc01', '120e000200000000', '120300022400',
                   '12030002241a0000000000000000', '102000027fc0000000000000']:
            with self.assertRaises(pnn.ProtocolError, msg=tx):
                catalog.serve_one(Stream(bytes.fromhex(tx)))
        for tx in ['', '12', '12030002', '1203000224', '12030002241a00']:
            with self.assertRaises(EOFError):
                catalog.serve_one(Stream(bytes.fromhex(tx)))
        for rx in ['17','1919','1917']:
            with self.assertRaises(pnn.ProtocolError):
                pnn.query(Stream(bytes.fromhex(rx)), ROWS[2])
        with self.assertRaises(pnn.ProtocolError):
            pnn.query(Stream(pnn.MORE), ROWS[2], pnn.FULL, 32)

    def test_invalid_inputs(self):
        for word in (-1, 0x80000000, 0x7f800000, 0x7fc00000, ONE+1, 0.5):
            with self.assertRaises(pnn.ProtocolError):
                pnn.query(Stream(b""), (word,))
        for rows in ([], [(0,), (0,0)], [()], [(0,)*4097]):
            with self.assertRaises(pnn.ProtocolError):
                pnn.Catalog(rows)


if __name__ == "__main__":
    unittest.main()
