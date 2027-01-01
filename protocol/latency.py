"""Compare the original and optimized receiver with fixed inputs and wire depths."""
import argparse
import csv
from contextlib import ExitStack
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import pnn
from benchmark import fixture, loopback, measure, oracle, threadpool_limits, words


class Original(pnn.Catalog):
    """Pre-optimization methods from 000986d. Other protocol code is identical."""
    def _nearest(self, x):
        def cost(i):
            return sum((u-v)**2 for u, v in zip(self.rows[i], x))
        return min(range(len(self.rows)), key=cost)

    def _certify(self, lo, hi, constrained):
        a = self._nearest(pnn._point(lo, hi, constrained))
        for b, row in enumerate(self.rows):
            if a == b:
                continue
            c = tuple(u-v for u, v in zip(self.rows[a], row))
            gap = self.norms[b] - self.norms[a] + 2*pnn._minimum(c, lo, hi, constrained)
            if gap < 0 or (gap == 0 and b < a):
                return None
        return a


def inputs(q, k):
    mask = (1 << (32-k))-1
    return (tuple(map(pnn.units, q)), tuple(pnn.units(w & ~mask) for w in q),
            tuple(pnn.units(min(pnn.ONE, w | mask)) for w in q))


def local(catalog, data, mode):
    """Decoded server-only work, including the full scan on refinement."""
    x, lo, hi = data
    if mode == pnn.FULL:
        return catalog._nearest(x), False
    hit = catalog._certify(lo, hi, True)
    return (catalog._nearest(x), True) if hit is None else (hit, False)


def detail_counts(catalog, cases):
    original = pnn._minimum
    calls = 0

    def counted(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    with patch.object(pnn, "_minimum", counted):
        results = [local(catalog, case, pnn.SUM) for case in cases]
    return calls, results


def run(name, k, passes, out):
    records, _, tests = fixture(name)
    qs = words(tests)
    targets = oracle(records, tests)
    cases = [inputs(q, k) for q in qs]
    catalogs = {"original": Original(words(records)), "optimized": pnn.Catalog(words(records))}
    counts, expected = detail_counts(catalogs["original"], cases)
    after, actual = detail_counts(catalogs["optimized"], cases)
    if expected != actual or [r[0] for r in actual] != targets:
        raise AssertionError("changed decision or refinement")
    print(name, "detail checks", counts, "->", after)
    configs = [(version, mode) for version in catalogs for mode in (pnn.FULL, pnn.SUM)]
    rows = []
    with ExitStack() as stack:
        sockets = {v: stack.enter_context(loopback(c)) for v, c in catalogs.items()}
        for repeat in range(-1, passes):
            # Short warm-up per dataset, then paired passes with rotating order.
            for i in range(min(8, len(qs)) if repeat == -1 else len(qs)):
                offset = (repeat+i) % len(configs)
                for version, mode in configs[offset:]+configs[:offset]:
                    depth = k if mode == pnn.SUM else 32
                    start = perf_counter_ns()
                    index, more = local(catalogs[version], cases[i], mode)
                    cpu_path = perf_counter_ns() - start
                    sent, received, refined, bypass, total = measure(
                        sockets[version], qs[i], targets[i], mode, depth)
                    if (index != targets[i] or bypass or more != refined or
                            more != (mode == pnn.SUM and expected[i][1])):
                        raise AssertionError("mismatch with independent reference or wire path")
                    if repeat >= 0:
                        rows.append((version, mode, i, repeat, more, sent+received, cpu_path, total))
    for version, mode in configs:
        group = [r for r in rows if r[:2] == (version, mode)]
        label = "SUM" if mode == pnn.SUM else "FULL"
        if out:
            for r in group:
                out.writerow((name, version, label, *r[2:]))
        times = [round(median(r[j] for r in group)/1000, 1) for j in (-2, -1)]
        direct = median(r[-1] for r in group if not r[4])/1000
        print(version, label, "median us: server, TCP, TCP one exchange", *times, round(direct, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=5)
    parser.add_argument("--csv", help="create a new timing file")
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("passes must be positive")
    with ExitStack() as stack, threadpool_limits(limits=1):
        out = None
        if args.csv:
            out = csv.writer(stack.enter_context(open(args.csv, "x", newline="")),
                             lineterminator="\n")
            out.writerow(("dataset", "receiver", "mode", "offset", "pass", "more",
                          "bytes", "server_ns", "tcp_ns"))
        for dataset, width in (("wine", 14), ("digits", 14), ("blobs32", 10)):
            run(dataset, width, args.passes, out)
