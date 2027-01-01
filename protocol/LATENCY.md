# Why did localhost latency increase?

**1 January 2027** · [Implementation](pnn.py) · [Paired benchmark](latency.py) · [Raw measurements](latency.csv) · [Original TCP results](results.csv)

The original SUM receiver scanned the catalog once to nominate the nearest row and then compared that row in detail with almost every rival. Even distant rivals incurred a sort and an exact calculation of their best possible advantage. FULL performed only the first scan. We found no evidence of a timing error, extra protocol messages or a TCP delay that explained the gap.

## What changed

The receiver now keeps the squared distances from the nomination scan. A single conservative bound rules out distant rivals before the detailed calculation. Only nearby rivals need the original test. Both FULL and SUM also reuse the catalog's existing squared norms to evaluate distances by dot product with exact integers.

| Workload | Detailed checks before | Detailed checks after | SUM median before | SUM median after | FULL median after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wine | 4,093 | 8 | 949 µs | 266 µs | 247 µs |
| Digits | 19,885 | 32 | 2,364 µs | 417 µs | 402 µs |
| Blobs32 | 18,599 | 239 | 4,087 µs | 880 µs | 762 µs |

Counts are for one pass over the 356 queries. In total, detailed checks fell from 42,577 to 279. The optimization removed 99.34% of these checks. The catalog scan is still required. Certification now stores one extra integer distance per catalog row, which costs memory proportional to the catalog size.

Median SUM latency over TCP fell by 71.9%, 82.4% and 78.5%, respectively. The remaining median premiums over the optimized FULL baseline were 8.1%, 3.8% and 15.5%. A particular machine, sample mix and Python runtime determine these numbers. A small median difference on this host does not establish a consistent advantage across runs or platforms.

## How we isolated the cost

The first control ran just the server search on decoded inputs with no sockets, framing or packing. The second measured the entire client request over an established TCP loopback connection. Restricting the latter to queries that needed no follow-up removes the additional round trip as a possible explanation for those cases.

| Workload | Version | Decoded FULL | Decoded SUM | TCP FULL | TCP SUM, no follow-up only |
| --- | --- | ---: | ---: | ---: | ---: |
| Wine | Original | 103 µs | 550 µs | 275 µs | 1,002 µs |
| Wine | Optimized | 85 µs | 105 µs | 247 µs | 258 µs |
| Digits | Original | 265 µs | 1,973 µs | 594 µs | 2,340 µs |
| Digits | Optimized | 194 µs | 229 µs | 402 µs | 406 µs |
| Blobs32 | Original | 737 µs | 5,089 µs | 1,057 µs | 4,142 µs |
| Blobs32 | Optimized | 493 µs | 638 µs | 762 µs | 827 µs |

These are medians of separate wall-clock runs. The decoded path includes a second scan if refinement was needed. The last column excludes those queries and therefore uses a different subset. Do not subtract these medians to estimate network overhead. The original slowdown is visible even with TCP removed and even on single-exchange queries.

Profiling the original certificate separately with Python's cProfile attributed about 54% to 62% of cumulative certificate time to the linear minimization routine across the three workloads. The routine repeatedly formed dot products, sorted coefficients and allocated the remaining probability mass. The benchmark measures the combined effect of the two changes. It does not isolate the contribution of each optimization.

## Why the shortcut preserves exactness

Let x be the feasible point used to nominate a, and R an upper bound on the distance from x to any admissible query y. A rival b can be skipped whenever

```math
\|b-x\|_2 > \|a-x\|_2 + 2R.
```

By the triangle inequality, b can get at most R closer and a at most R farther as x moves to y. The strict inequality guarantees b still loses. Equality continues to the original comparison to preserve index-based tie breaking.

For each coordinate, start with the decoded prefix interval. Under normalization, intersect it with the interval obtained by subtracting the other coordinates' largest possible sum from the lower total and their smallest possible sum from the upper total. The sum of the squared farthest endpoint displacements bounds squared distance from x. The endpoints need not be jointly attainable for this upper bound to hold.

If A is the best squared distance at x and B is the squared radius bound, the squared cutoff is A + 4B + √(16AB). Python's integer square root rounds down. Since the compared squared distances are integers, comparing them strictly against this floor is exact. All products and differences use arbitrary-precision integers.

## Reproduce the investigation

Install the [benchmark dependencies](requirements.txt) as in the [protocol README](README.md#reproduce). From the protocol directory run

```bash
python -m unittest -v
python latency.py --passes 5 --csv local-latency.csv
```

The script preserves the search methods from [000986d](https://github.com/zfifteen/one-bit-per-prime/commit/000986dd086ddcbdae1166124d7c97258419a105). Both implementations share the same sender, wire code, data, query order and catalog contents. Test widths are fixed at the original calibration choices of 14, 14 and 10 bits. Each receiver has its own persistent connection with TCP_NODELAY. We warmed up on eight queries per workload and rotated the order of the four configurations over five passes. Timing excludes fixture preparation, oracle evaluation and separate instrumentation for counting detailed checks.

All 7,120 timed exchanges matched the independent exhaustive reference. No refinement decision changed. An additional run of the [four-policy benchmark](benchmark.py) reproduced all non-timing fields of the original 1,424 transactions, including both byte counters. Regression tests also compare against the unscreened certificate on 600 generated regions and exercise equality at the cutoff.
