"""PNN/1, draft. Standalone Python 3.10+ implementation, standard library only."""
import struct
from dataclasses import dataclass
from math import isqrt
from operator import mul

FULL, BOX, SUM, OMIT = 0x10, 0x11, 0x12, 0x13
MATCH, MORE, TAIL = b"\x18", b"\x19", b"\x1a"
HEADER = struct.Struct("!BBH")
ONE = 0x3F800000
UNIT = 1 << 149
TOL = UNIT >> 20
MAX_D = 4096
Row = tuple[int, ...]


class ProtocolError(ValueError):
    """Discard the connection after a framing or domain error."""


def units(word: int) -> int:
    """Decode positive binary32 as integer multiples of 2**-149."""
    if type(word) is not int or not 0 <= word <= ONE:
        raise ProtocolError("expected +0 through 1 in binary32")
    e, f = divmod(word, 1 << 23)
    return ((1 << 23) + f) << (e - 1) if e else f


def _sizes(mode, k, d):
    if not 1 <= d <= MAX_D:
        raise ProtocolError("bad dimension")
    if mode == FULL and k == 32:
        return (32,) * d
    if mode in (SUM, BOX) and 1 <= k <= 31:
        return (k,) * d
    if mode == OMIT and k == 0 and d >= 2:
        return (32,) * (d - 1) + (0,)
    raise ProtocolError("bad mode, version or depth")


def _read(stream, n):
    data = bytearray()
    while len(data) < n:
        chunk = stream.recv(n - len(data))
        if not chunk:
            raise EOFError("incomplete PNN frame")
        data.extend(chunk)
    return bytes(data)


def _pack(values, sizes):
    out = bytearray()
    buf = bits = 0
    for value, width in zip(values, sizes, strict=True):
        buf = (buf << width) | value
        bits += width
        while bits >= 8:
            bits -= 8
            out.append(buf >> bits)
            buf &= (1 << bits) - 1
    if bits:
        out.append(buf << (8 - bits))
    return bytes(out)


def _unpack(stream, sizes):
    data = iter(_read(stream, (sum(sizes) + 7) // 8))
    buf = bits = 0
    values = []
    for width in sizes:
        while bits < width:
            buf = (buf << 8) | next(data)
            bits += 8
        bits -= width
        values.append(buf >> bits)
        buf &= (1 << bits) - 1
    if buf:
        raise ProtocolError("nonzero padding")
    return tuple(values)


def _point(lo, hi, constrained):
    """Pick a feasible point for nomination, in the continuous relaxation."""
    if not constrained:
        return lo
    need = UNIT - TOL - sum(lo)
    if need < -2*TOL or sum(hi) < UNIT - TOL:
        raise ProtocolError("impossible sum")
    x = list(lo)
    for j, upper in enumerate(hi):
        if need <= 0:
            break
        delta = min(need, upper - x[j])
        x[j] += delta
        need -= delta
    return tuple(x)


def _minimum(c, lo, hi, constrained):
    """Minimum dot product on a box, optionally intersected with a sum band."""
    if not constrained:
        return sum(v * (a if v >= 0 else b) for v, a, b in zip(c, lo, hi))
    base = sum(lo)
    low = UNIT - TOL - base
    high = UNIT + TOL - base
    value = sum(v*z for v, z in zip(c, lo))
    used = 0
    for j in sorted(range(len(c)), key=c.__getitem__):
        budget = (high if c[j] < 0 else low) - used
        if budget <= 0:
            break
        take = min(budget, hi[j] - lo[j])
        used += take
        value += c[j]*take
    return value


def _radius2(x, lo, hi, constrained):
    """Upper bound on squared displacement from x for any compatible query."""
    if constrained:
        # For coordinate i, subtract the other coordinates' extreme sums.
        lower = UNIT - TOL - sum(hi)
        upper = UNIT + TOL - sum(lo)
        return sum(max(v - max(a, lower + b), min(b, upper + a) - v)**2
                   for v, a, b in zip(x, lo, hi))
    # With independent intervals, nomination always uses the lower corner.
    return sum((b-a)**2 for a, b in zip(lo, hi))


class Catalog:
    """Ordered, fixed server rows. Ties go to the smallest row index."""
    def __init__(self, rows):
        self.rows = tuple(tuple(map(units, row)) for row in rows)
        if not 1 <= len(self.rows) <= 2**32:
            raise ProtocolError("invalid catalog size")
        self.d = len(self.rows[0])
        if not 1 <= self.d <= MAX_D or any(len(row) != self.d for row in self.rows):
            raise ProtocolError("invalid catalog shape")
        self.norms = tuple(sum(v*v for v in row) for row in self.rows)

    def _distances(self, x):
        # Reuse each row's cached norm. All operands are Python integers,
        # so cancellation in the expanded square is exact.
        xx = sum(map(mul, x, x))
        return (xx + norm - 2*sum(map(mul, row, x))
                for row, norm in zip(self.rows, self.norms))

    def _nearest(self, x):
        return min((cost, i) for i, cost in enumerate(self._distances(x)))[1]

    def _certify(self, lo, hi, constrained):
        x = _point(lo, hi, constrained)
        distances = list(self._distances(x))
        best = min(distances)
        a = distances.index(best)
        # A rival farther than dist(a, x) + 2R cannot win anywhere in
        # the radius-R ball. Round down the squared cutoff, since all
        # squared distances are integers. Keep equality for the tie rule.
        radius2 = _radius2(x, lo, hi, constrained)
        cutoff = best + 4*radius2 + isqrt(16*best*radius2)
        for b, row in enumerate(self.rows):
            if a == b or distances[b] > cutoff:
                continue
            c = tuple(u-v for u, v in zip(self.rows[a], row))
            gap = self.norms[b] - self.norms[a] + 2*_minimum(c, lo, hi, constrained)
            if gap < 0 or (gap == 0 and b < a):
                return None
        return a

    def serve_one(self, stream):
        """Receive one request on a blocking, ordered byte stream."""
        mode, k, d = HEADER.unpack(_read(stream, HEADER.size))
        if d != self.d:
            raise ProtocolError("catalog dimension mismatch")
        sizes = _sizes(mode, k, d)
        rest = tuple(32-n for n in sizes)
        head = _unpack(stream, sizes)
        raw = tuple(v << n for v, n in zip(head, rest))
        lo = tuple(map(units, raw))
        if mode == FULL:
            winner = self._nearest(lo)
        else:
            hi = tuple(units(min(ONE, w + (1 << n) - 1)) for w, n in zip(raw, rest))
            constrained = mode in (SUM, OMIT)
            winner = self._certify(lo, hi, constrained)
            if winner is None:
                stream.sendall(MORE)
                if _read(stream, 1) != TAIL:
                    raise ProtocolError("expected suffix")
                suffix = _unpack(stream, rest)
                x = tuple(units(w | v) for w, v in zip(raw, suffix))
                if constrained and abs(sum(x) - UNIT) > TOL:
                    raise ProtocolError("suffix violates sum contract")
                winner = self._nearest(x)
        stream.sendall(MATCH + struct.pack("!I", winner))
        return winner


@dataclass(frozen=True)
class Result:
    index: int
    mode: int
    refined: bool
    sent: int
    received: int


def query(stream, row: Row, mode=SUM, k=14) -> Result:
    """Request an exact match. Send FULL automatically if a sum check fails."""
    d = len(row)
    sizes = _sizes(mode, k, d)
    total = sum(map(units, row))
    if mode in (SUM, OMIT) and abs(total - UNIT) > TOL:
        mode, k = FULL, 32
        sizes = _sizes(mode, k, d)
    rest = tuple(32-n for n in sizes)
    head = _pack((w >> n for w, n in zip(row, rest)), sizes)
    stream.sendall(HEADER.pack(mode, k, d) + head)
    sent = HEADER.size + len(head)
    tag = _read(stream, 1)
    refined = tag == MORE
    if refined:
        if mode == FULL:
            raise ProtocolError("cannot refine a complete request")
        tail = _pack((w & ((1 << n) - 1) for w, n in zip(row, rest)), rest)
        stream.sendall(TAIL + tail)
        sent += 1 + len(tail)
        tag = _read(stream, 1)
    if tag != MATCH:
        raise ProtocolError("expected match")
    index, = struct.unpack("!I", _read(stream, 4))
    return Result(index, mode, refined, sent, 5 + int(refined))
