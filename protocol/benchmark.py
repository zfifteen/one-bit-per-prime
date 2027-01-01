"""PNN/1 paired TCP benchmark. Run from this directory with Python 3.12."""
import argparse
import csv
import platform
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import ceil
from statistics import median
from time import perf_counter_ns

import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_wine, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pnn import BOX, FULL, OMIT, SUM, Catalog, query

SEED = 40731
WIDTHS = tuple(range(10, 31, 2))


def fixture(name):
    if name == "wine":
        x, y = load_wine(return_X_y=True)
    elif name == "digits":
        x, y = load_digits(return_X_y=True)
    else:
        x, y = make_blobs(n_samples=1600, centers=32, n_features=24,
                          cluster_std=6, random_state=SEED)
    train, hold, labels, _ = train_test_split(
        x, y, test_size=.3, random_state=SEED, stratify=y)
    scaler = StandardScaler().fit(train)
    a, b = [scaler.transform(z).astype(np.float32) for z in (train, hold)]
    net = MLPClassifier(hidden_layer_sizes=(48,), max_iter=600,
                        random_state=SEED, tol=.001).fit(a, labels)
    for arr in net.coefs_ + net.intercepts_:
        arr.flags.writeable = False
    outputs = net.predict_proba(np.vstack((a[:128], b)))
    if outputs.dtype != np.float32:
        raise TypeError("Require native binary32 probabilities")
    n = min(128, len(a))
    cal = min(32, len(b)//3)
    return outputs[:n], outputs[n:n+cal], outputs[n+cal:n+cal+160]


def oracle(records, queries):
    """Independent exhaustive reference. Derive a common dyadic denominator
    from Python float ratios with no dependency on the protocol's bit logic.
    """
    ratios = [[float(v).as_integer_ratio() for v in row]
              for row in np.vstack((records, queries))]
    scale = max(d for row in ratios for _, d in row)
    exact = [[n * (scale // d) for n, d in row] for row in ratios]
    def cost(x, y):
        return sum((u - v)**2 for u, v in zip(x, y, strict=True))
    return [min(range(len(records)), key=lambda i: cost(exact[i], q))
            for q in exact[len(records):]]


def words(matrix):
    return list(map(tuple, matrix.view(np.uint32).tolist()))


class Meter:
    """Count bytes at the socket boundary independently of protocol accounting."""
    def __init__(self, connection):
        self.connection = connection
        self.sent = self.received = 0

    def sendall(self, buf):
        self.connection.sendall(buf)
        self.sent += len(buf)

    def recv(self, n):
        data = self.connection.recv(n)
        self.received += len(data)
        return data


@contextmanager
def loopback(catalog):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        with socket.create_connection(listener.getsockname(), 10) as client:
            server, _ = listener.accept()
            with server, ThreadPoolExecutor(max_workers=1) as pool:
                for s in (client, server):
                    s.settimeout(10)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

                def serve():
                    while True:
                        try:
                            catalog.serve_one(server)
                        except EOFError:
                            return
                job = pool.submit(serve)
                try:
                    yield Meter(client)
                finally:
                    client.shutdown(socket.SHUT_WR)
                    job.result()


def measure(conn, row, target, mode, depth):
    start = perf_counter_ns()
    result = query(conn, row, mode, depth)
    elapsed = perf_counter_ns() - start
    if (result.sent, result.received) != (conn.sent, conn.received):
        raise AssertionError("wire byte mismatch")
    if result.index != target:
        raise AssertionError((mode, depth, target, result.index))
    conn.sent = conn.received = 0
    return (result.sent, result.received, int(result.refined),
            int(result.mode == FULL and mode != FULL), elapsed)


def run(name, writer):
    records, cal, test = fixture(name)
    truth = oracle(records, np.vstack((cal, test)))
    print(f"{name}: d={records.shape[1]} catalog={len(records)} "
          f"calibration={len(cal)} test={len(test)}")
    with loopback(Catalog(words(records))) as conn:
        configs = [("FULL", FULL, 32), ("OMIT", OMIT, 0)]
        for label, mode in (("BOX", BOX), ("SUM", SUM)):
            def traffic(k):
                return sum(sum(measure(conn, q, t, mode, k)[:2])
                           for q, t in zip(words(cal), truth[:len(cal)], strict=True))
            configs.append((label, mode, min(WIDTHS, key=traffic)))
        results = {label: [] for label, _, _ in configs}
        for i, (row, target) in enumerate(zip(words(test), truth[len(cal):], strict=True)):
            # Rotate order so the same implementation does not always run first.
            j = i % len(configs)
            for label, mode, depth in configs[j:] + configs[:j]:
                result = measure(conn, row, target, mode, depth)
                results[label].append(result)
                if writer:
                    writer.writerow([name, i, label, depth, target, *result])
    baseline = sum(a+b for a, b, *_ in results["FULL"])
    for label, mode, depth in configs:
        sent, received, extra, escaped, times = zip(*results[label])
        total = sum(sent) + sum(received)
        p95 = sorted(times)[ceil(.95*len(times))-1]
        print(f"  {label:4} k={depth:2} bytes={total:5} mean={total/len(test):6.2f}"
              f" saved={1-total/baseline:7.2%} more={sum(extra):3} bypass={sum(escaped):3}"
              f" median/p95 us={median(times)/1000:.1f}/{p95/1000:.1f}")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--csv", help="create a new per-query results file")
    path = args.parse_args().csv
    print(platform.system(), platform.machine(), sys.version.split()[0],
          "numpy", np.__version__, "sklearn", sklearn.__version__)
    output = open(path, "x", newline="", encoding="utf-8") if path else None
    try:
        writer = csv.writer(output, lineterminator="\n") if output else None
        if writer:
            writer.writerow(["dataset", "test_offset", "policy", "depth", "verified_index",
                             "client_bytes", "server_bytes", "refined", "bypass", "elapsed_ns"])
        with threadpool_limits(limits=1):
            for dataset in ("wine", "digits", "blobs32"):
                run(dataset, writer)
    finally:
        if output:
            output.close()
