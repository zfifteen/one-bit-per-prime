"""Paired payload simulation. Run python -m applications.inference.audit_payload."""
from collections import Counter

from threadpoolctl import threadpool_limits

from .frozen_digits import frozen_outputs, snapshot, words
from .prefix_search import Catalog, EPS, UNIT, planes, vector


def packet(stream, count, width):
    """Pack one chunk in plane-major order with leading byte padding."""
    value = 0
    for _ in range(count):
        for bit in next(stream):
            value = (value << 1) | bit
    return value.to_bytes((count * width + 7) // 8, 'big')


def unpack(payload, count, width):
    value = int.from_bytes(payload, 'big')
    for stop in range(count * width, 0, -width):
        yield tuple((value >> (stop - i - 1)) & 1 for i in range(width))


def exchange(catalog, query, depth, eps):
    """Model a complete suffix request when the initial packet is insufficient."""
    sizes = []

    def traffic():
        sender = planes(query)
        for count in (depth, 32 - depth):
            payload = packet(sender, count, catalog.width)
            sizes.append(len(payload))
            yield from unpack(payload, count, catalog.width)

    result = catalog.search(traffic(), eps=eps, first=depth)
    return result.index, sum(sizes), len(sizes) == 2


def audit():
    model, before, _, _, scores, records = frozen_outputs()
    queries = words(scores)
    catalog = Catalog(words(records))
    if any(abs(sum(vector(q)) - UNIT) > EPS for q in queries):
        raise ValueError("Fixture does not meet the probability sum contract")
    targets = [catalog.nearest(vector(q)) for q in queries]
    for depth in (14, 18):
        counts = Counter()
        for q, target in zip(queries, targets, strict=True):
            cut = tuple(w >> (32-depth) << (32-depth) for w in q)
            mismatch = catalog.nearest(vector(cut)) != target
            counts["zero fill changed"] += mismatch
            counts["zero fill outside band"] += abs(sum(vector(cut))-UNIT) > EPS
            for name, eps in (("box", None), ("sum", EPS)):
                index, size, fallback = exchange(catalog, q, depth, eps)
                if index != target:
                    raise AssertionError((depth, name, index, target))
                counts[name + " bytes"] += size
                counts[name + " fallbacks"] += fallback
                counts[name + " mismatch certified"] += mismatch and not fallback
        print(depth, "bits,", len(queries), "exact matches per method", dict(counts))
        print("fraction saved vs box:", 1 - counts["sum bytes"] / counts["box bytes"])
    if before != snapshot(model):
        raise AssertionError("Parameters changed")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit()
