"""Fit one model, freeze it, then audit integer comparisons on the same outputs."""
from collections import Counter
from statistics import mean

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

if __package__:
    from .posthoc import depths, rank, scaled, squared, top_set
else:
    from posthoc import depths, rank, scaled, squared, top_set

SEED = 20270101


def words(matrix):
    """Interpret existing native float32 storage without numeric conversion."""
    if matrix.dtype != np.float32 or matrix.ndim != 2:
        raise ValueError("Expected a native binary32 matrix")
    return [tuple(row) for row in matrix.view(np.uint32).tolist()]


def snapshot(model):
    return tuple(a.tobytes() for a in model.coefs_ + model.intercepts_)


def frozen_outputs():
    """Fit the fixture once and expose exactly the outputs used by both audits."""
    data, labels = load_digits(return_X_y=True)
    train, test, y_train, y_test = train_test_split(
        data.astype(np.float32) / 16, labels, test_size=0.2,
        random_state=SEED, stratify=labels,
    )
    model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=400,
                          tol=0.0005, random_state=SEED).fit(train, y_train)
    before = snapshot(model)
    for layer in model.coefs_ + model.intercepts_:
        layer.flags.writeable = False

    # The interface starts *after* predict_proba, including its softmax.
    scores = model.predict_proba(test)
    catalog = model.predict_proba(train)
    return model, before, test, y_test, scores, catalog


def audit():
    model, before, test, y_test, scores, catalog = frozen_outputs()
    queries, records = words(scores), words(catalog)
    for original, raw in [(scores, queries), (catalog, records)]:
        if np.asarray(raw, dtype=np.uint32).tobytes() != original.tobytes():
            raise AssertionError("Changed binary32 payload")

    reference = np.argsort(-scores, axis=1, kind="stable")
    ordered = np.array([rank(row) for row in queries])
    np.testing.assert_array_equal(ordered, reference)
    predicted = model.classes_[ordered[:, 0]]
    np.testing.assert_array_equal(predicted, model.predict(test))
    print("queries, catalog, scores per row:", len(test), len(catalog), scores.shape[1])
    print("correct labels:", int((predicted == y_test).sum()))
    print("full ranking mismatches: 0")
    cuts = []
    for q, order in zip(queries, reference):
        row = []
        for k in (1, 3):
            members, used = top_set(q, k)
            expected_depth, all_depth = depths(q, k)
            if members != set(order[:k]) or used != expected_depth:
                raise AssertionError("Incorrect prefix decision")
            row.append(used)
        cuts.append((*row, all_depth))
    for name, values in zip(("winner", "top-3 set", "all ranks"), zip(*cuts)):
        print(name, "mean/max prefix:", round(mean(values), 3), max(values))

    distinct = {w for q in queries for w in q}
    print("distinct test scores, depth to separate all:", len(distinct), depths(distinct, 1)[1])

    # Resolve ties by the first catalog position for all three searches.
    exact_records = [tuple(map(scaled, row)) for row in records]
    raw_catalog = [int.from_bytes(row.tobytes(), "big") for row in catalog]
    floating_catalog = catalog.astype(np.float64)
    counts = Counter()
    for i, q in enumerate(queries):
        exact_q = tuple(map(scaled, q))
        nearest = min(range(len(records)), key=lambda j: squared(exact_q, exact_records[j]))
        floating = np.argmin(np.sum((floating_catalog - scores[i]) ** 2, axis=1))
        raw = int.from_bytes(scores[i].tobytes(), "big")
        hamming = min(range(len(records)), key=lambda j: (raw ^ raw_catalog[j]).bit_count())
        counts["float64"] += int(floating != nearest)
        counts["hamming"] += int(hamming != nearest)
    print("float64 vs exact nearest mismatches:", counts["float64"])
    print("raw Hamming vs exact nearest mismatches:", counts["hamming"])
    if snapshot(model) != before:
        raise AssertionError("Parameters changed")
    print("parameter bytes unchanged: yes")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        audit()
