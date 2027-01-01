# PNN/1 · Prefix Nearest Neighbor Protocol

**Working draft · 1 January 2027** · [Wire specification](SPEC.md) · [Reference implementation](pnn.py) · [Conformance tests](test_pnn.py) · [Raw benchmark results](results.csv)

A device has ten scores from a trained model. A server has the reference catalog. How much does the device have to send for the server to select the same record as an exhaustive search?

PNN/1 sends the first few bits of each score. The server considers all values the missing bits could represent. When the scores are probabilities, the sender also checks that their total is close to one. That single constraint can rule out enough possibilities to settle the answer. If any rival could still win, the server asks for the remaining bits once.

**Result.** Over a local TCP connection, the normalization-aware protocol returned the exact nearest row on all 356 held-out queries across three workloads. Application traffic fell by 25.0% to 54.8% compared with full transmission. The Python implementation took longer on localhost in all three workloads.

**Latency investigation.** [An exact distance bound](LATENCY.md) eliminated 99.34% of the detailed rival checks on these queries. Together with cached squared norms it cut median SUM latency by 72% to 82% in a paired rerun. FULL remained faster on localhost. The original measurements below are preserved for comparison.

## Run the demo

Copy this directory by itself or run these commands from the repository root. The demo and tests use Python 3.10 or newer and only the standard library.

```bash
cd protocol
python3 demo.py
python3 -m unittest -v
```

The demo connects two local sockets. The full request uses 17 bytes. A 14-bit prefix settles the same match in 13 bytes. A three-bit prefix triggers refinement and costs 20 bytes. Overly short requests can increase traffic.

## Integrate it

The server constructs a `Catalog` from ordered rows. The client calls `query` on the other end of an existing blocking byte stream. Use the same catalog version and feature order throughout a session. See [demo.py](demo.py) for a complete exchange.

```python
from pnn import Catalog, SUM, query

# Server side, once per connection or shared immutable catalog
catalog = Catalog(reference_rows)
# Server side, once per request
catalog.serve_one(server_socket)

# Client side, in a separate process or thread
result = query(client_socket, score_words, mode=SUM, k=14)
print(result.index, result.refined, result.sent + result.received)
```

Each row is a tuple of unsigned integer **bit patterns** for nonnegative binary32 scores through one. For a native NumPy float32 array, use `tuple(scores.view(np.uint32).tolist())` on one row. Keep the original words for possible refinement. The protocol never needs access to model weights. The earlier floating-point inference still runs.

The server returns a catalog position, not a predicted class or a probability. Exactness means agreement with squared Euclidean distance on the stored binary32 values using exact arithmetic, with ties resolved by catalog order. The client checks the normalization bound on every query. SUM and OMIT revert to FULL when that check fails. See [the specification](SPEC.md) for input restrictions, error handling and trust assumptions.

## Four policies

| Policy | Initial request | If uncertain |
| --- | --- | --- |
| FULL | All 32 bits per score | Already complete |
| BOX | Equal-length prefixes, independent coordinate intervals | Send every missing bit |
| SUM | Same prefix format with an additional bound on the probability sum | Send every missing bit |
| OMIT | Send every score except the last, using the same sum bound | Send the missing word |

The comparison with BOX isolates the value of the sum constraint when widths match. OMIT tests a simpler way to exploit normalization. A trusted sender may use SUM when the total differs from one by at most 2⁻²⁰. This is a checked property of each transmitted row, not an assumption about every model.

## Held-out TCP benchmark

### Reproduce

From this directory, with Python 3.12 installed, run the following. The CSV path must be new to avoid overwriting an earlier result.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --csv local-run.csv
```

The [benchmark](benchmark.py) uses a persistent TCP connection on 127.0.0.1 with TCP_NODELAY. A separate meter counts the actual bytes sent and received by the client, including both message headers, feedback, suffixes and result IDs. It cross-checks the library's own counters. Counts exclude connection setup, transport headers, retransmissions, encryption and link framing. The timer spans input validation through receipt of the answer. The original model runs before timing.

The independent reference derives exact ratios from the emitted floating-point values, finds their common denominator and exhaustively sums squared integer differences. It uses none of the protocol's decoding, distance or certification routines. Every response is checked against that result. This benchmark is implemented by the project team. Independent third-party replication remains open.

### Workloads and calibration

We used scikit-learn Wine and Digits plus a synthetic 32-class Gaussian mixture. Digits uses a fresh split of the same source dataset as the earlier case study. We reserved 30% of each dataset by stratified random splitting. We fitted a standard scaler on the training rows and trained a separate 48-hidden-unit perceptron on binary32 features for each workload. The models were frozen before probability extraction. The catalog used up to the first 128 training outputs. Calibration and test queries came from disjoint parts of the reserved rows. Seed 40731 controls the split, model initialization and synthetic generator.

| Workload | Scores | Catalog rows | Calibration | Test | BOX bits | SUM bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wine | 3 | 124 | 18 | 36 | 18 | 14 |
| Digits | 10 | 128 | 32 | 160 | 20 | 14 |
| Blobs32 | 32 | 128 | 32 | 160 | 16 | 10 |

We tested every even width from 10 through 30 on the calibration queries, minimizing total application bytes for BOX and SUM separately. The smaller width wins a calibration tie. The selected widths remained fixed on the test queries. Each test query ran under all four policies in rotating order. Timings reflect a single paired run on Linux x86_64, CPython 3.12.16, NumPy 2.3.5 and scikit-learn 1.8.0 with numerical thread pools limited to one thread.

### Results

These are the [original receiver](https://github.com/zfifteen/one-bit-per-prime/tree/000986dd086ddcbdae1166124d7c97258419a105/protocol) results. For the current implementation see the [paired latency comparison](LATENCY.md).

Each row reports the mean application bytes per query, the number of requests requiring a suffix and two round-trip latency statistics in microseconds. All 1,424 test transactions matched the independent oracle. No sum check triggered a FULL bypass in this sample. Tests exercise bypass separately.

| Workload | Policy | Bytes/query | Suffix requests | Median µs | 95th percentile µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Wine | FULL | 21.00 | 0 | 240 | 1,125 |
| Wine | OMIT | 17.00 | 0 | 682 | 1,903 |
| Wine | BOX | 16.89 | 4 | 480 | 1,233 |
| Wine | **SUM** | **15.75** | 3 | 689 | 1,195 |
| Digits | FULL | 49.00 | 0 | 416 | 825 |
| Digits | OMIT | 45.00 | 0 | 1,322 | 2,027 |
| Digits | BOX | 35.91 | 18 | 905 | 1,500 |
| Digits | **SUM** | **28.09** | 7 | 1,556 | 2,498 |
| Blobs32 | FULL | 137.00 | 0 | 873 | 1,311 |
| Blobs32 | OMIT | 133.00 | 0 | 3,211 | 4,965 |
| Blobs32 | BOX | 80.84 | 19 | 2,009 | 3,145 |
| Blobs32 | **SUM** | **61.94** | 23 | 3,892 | 5,064 |

**Tradeoff.** In the 32-class workload SUM sent fewer bytes than BOX but needed four more follow-ups. On a high-latency link, the additional round trips may outweigh the byte savings. The current reference favors a short, inspectable proof over computational speed.

For a rough deployment screen, compare time saved sending fewer bytes with the extra local computation plus the probability of refinement times the additional network round-trip delay. On the original Digits run, mean savings were 20.91 bytes and the mean extra local time was about 1.20 ms. At a hypothetical 1 ms additional round trip, ignoring packet overhead, the break-even rate is roughly 135 kbit/s. This is an estimate. No physical bandwidth-limited link or energy measurements were used.

## Scope and prior work

The candidate contribution is a receiver that uses a checked probability-sum bound to certify an exact nearest row from prefixes of existing binary32 outputs, with a single optional suffix exchange. Related work includes [interactive nearest lattice point search](https://arxiv.org/abs/1801.10491), [spatial domination](https://arxiv.org/abs/2001.05581), [constrained ranking](https://doi.org/10.1145/3406113) and [progressive feature transmission](https://arxiv.org/abs/2112.07244). Priority for this combination has not been established.
