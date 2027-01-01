"""Read nonnegative binary32 probability planes and certify a nearest row.

Each incoming plane is a tuple of 0/1 integers in feature order. The sender
must guarantee scores in [0,1] and, when enabled, the stated sum tolerance.
Only the producer and the test oracle have access to complete query words.
"""
from dataclasses import dataclass
from collections.abc import Iterable
from .posthoc import scaled, squared

UNIT = 1 << 149
ONE = 0x3F800000
EPS = UNIT >> 20
Row = tuple[int, ...]


def vector(row: Row) -> Row:
    if not row or any(type(w) is not int or not 0 <= w <= ONE for w in row):
        raise ValueError("Expected nonnegative binary32 words up to 1")
    return tuple(map(scaled, row))


def planes(row: Row):
    """Producer for the experiment. Bit 31 is transmitted first."""
    for bit in range(31, -1, -1):
        yield tuple((word >> bit) & 1 for word in row)


def minimizer(costs: Row, low: Row, high: Row, eps: int | None) -> Row:
    """Minimize a linear cost on a nonempty interval box and optional sum band."""
    if eps is None:
        return tuple(a if c >= 0 else b for c, a, b in zip(costs, low, high))
    lower = max(0, UNIT - eps - sum(low))
    upper = UNIT + eps - sum(low)
    if upper < 0 or sum(high) < UNIT - eps:
        raise ValueError("No compatible probability vector")
    used = 0
    point = list(low)
    for j in sorted(range(len(costs)), key=costs.__getitem__):
        budget = (upper if costs[j] < 0 else lower) - used
        if budget <= 0:
            break
        increment = min(budget, high[j] - low[j])
        point[j] += increment
        used += increment
    return tuple(point)


@dataclass(frozen=True)
class Decision:
    index: int
    depth: int
    distances: int
    pair_checks: int


class Catalog:
    def __init__(self, words: Iterable[Row]):
        self.rows = tuple(map(vector, words))
        if not self.rows or len({len(r) for r in self.rows}) != 1:
            raise ValueError("Expected a nonempty rectangular catalog")
        self.width = len(self.rows[0])
        self.norm = tuple(sum(x*x for x in row) for row in self.rows)

    def nearest(self, x: Row) -> int:
        return min(range(len(self.rows)), key=lambda i: squared(x, self.rows[i]))

    def search(self, stream: Iterable[Row], eps: int | None = None,
               first: int = 8) -> Decision:
        """Probe at 'first' planes, then after each additional plane.

        eps=None is the default. A numeric eps is a trusted producer contract
        expressed in units of 2**-149. Inconsistent prefixes raise an error,
        but the decoder cannot verify an unobserved suffix.
        """
        if not 0 <= first <= 32 or (eps is not None and eps < 0):
            raise ValueError("Invalid depth or sum tolerance")
        active = list(range(len(self.rows)))
        prefix = (0,) * self.width
        reader = iter(stream)
        distances = pair_checks = 0
        for depth in range(33):
            if depth:
                bits = next(reader, None)
                if bits is None or len(bits) != self.width or any(b not in (0, 1) for b in bits):
                    raise ValueError("Missing or malformed query plane")
                prefix = tuple(w | (b << (32-depth)) for w, b in zip(prefix, bits))
            if depth < first:
                continue
            low = vector(prefix)
            mask = (1 << (32-depth)) - 1
            high = tuple(scaled(min(ONE, w | mask)) for w in prefix)

            # Choose *any* feasible point. If the winner is forced, it wins here.
            x = minimizer((0,) * self.width, low, high, eps)
            a = min(active, key=lambda i: squared(x, self.rows[i]))
            distances += len(active)
            if depth == 32:
                return Decision(a, depth, distances, pair_checks)
            keep = []
            for b in active:
                if b == a:
                    keep.append(b)
                    continue
                pair_checks += 1
                c = tuple(u-v for u, v in zip(self.rows[a], self.rows[b]))
                corner = minimizer(c, low, high, eps)
                gap = self.norm[b] - self.norm[a] + 2*sum(v*z for v, z in zip(c, corner))
                if gap < 0 or (gap == 0 and b < a):
                    keep.append(b)
            active = keep
            if len(active) == 1:
                return Decision(a, depth, distances, pair_checks)
        raise AssertionError("Unreachable")
