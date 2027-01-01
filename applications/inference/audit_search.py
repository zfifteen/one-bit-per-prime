"""Run python3 -m applications.inference.audit_search from the repository root."""
from collections import Counter
from statistics import mean, median

from threadpoolctl import threadpool_limits

from .frozen_digits import frozen_outputs, snapshot, words
from .prefix_search import Catalog, EPS, UNIT, planes, vector
from .posthoc import rank


def audit():
    model, before, _, _, scores, records = frozen_outputs()
    queries = words(scores)
    catalog = Catalog(words(records))
    # This is a fixture check, unavailable to a streaming consumer in general.
    deviations = [abs(sum(vector(q))-UNIT) for q in queries]
    if max(deviations) > EPS:
        raise ValueError("Producer fails the experimental sum assumption")
    print("Maximum observed sum deviation:", max(deviations) / UNIT)
    runs = {None: [], EPS: []}
    truncations = Counter()
    for q in queries:
        results = {}
        for eps in runs:
            stream = planes(q)
            result = catalog.search(stream, eps)
            if sum(1 for _ in stream) != 32 - result.depth:
                raise AssertionError("Incorrect consumption")
            results[eps] = result
            runs[eps].append(result)
        # Only now reveal the exact query to the reference search.
        target = catalog.nearest(vector(q))
        if any(r.index != target for r in results.values()):
            raise AssertionError("Streaming search differed from exact search")
        if results[EPS].depth > results[None].depth:
            raise AssertionError("A valid constraint should never delay certification")
        for bits in (11, 18, 31):
            cut = tuple(v >> (32-bits) << (32-bits) for v in q)
            truncations[bits, "winner"] += rank(cut)[0] != rank(q)[0]
            truncations[bits, "ranking"] += rank(cut) != rank(q)
            truncations[bits, "neighbor"] += catalog.nearest(vector(cut)) != target
    if snapshot(model) != before:
        raise AssertionError("Parameters changed")
    for eps, run in runs.items():
        depths = [r.depth for r in run]
        print("box" if eps is None else "sum", len(run), "exact matches")
        print("mean, median, max:", mean(depths), median(depths), max(depths))
        print("counts:", sorted(Counter(depths).items()))
        # Replay a two-packet policy. The second packet carries the entire
        # remaining suffix whenever the first packet fails to certify.
        totals = {}
        for t in range(8, 33):
            first = (t * catalog.width + 7) // 8
            suffix = ((32 - t) * catalog.width + 7) // 8
            totals[t] = first * len(run) + suffix * sum(d > t for d in depths)
        print("minimum packed bytes, initial widths:", min(totals.values()),
              [t for t in totals if totals[t] == min(totals.values())])
        print("mean distances, pair checks:", mean(r.distances for r in run),
              mean(r.pair_checks for r in run))
    print("mean depth reduction:", 1 - sum(r.depth for r in runs[EPS]) /
          sum(r.depth for r in runs[None]))
    print("truncation changes:", dict(truncations))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit()
