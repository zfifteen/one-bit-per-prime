# Research notes · One Bit per Prime

**1 January 2027** · [Main result](../README.md) · [Integer inference](../applications/inference/README.md) · [Frozen model](../applications/inference/POSTHOC.md)

**Working question.** For a given decision, how soon can we prove that every admissible completion of a partial input gives the same answer?

## 1 January 2027 · Separation and decision precision

### 01. What the primes contribute

A prime can label any binary question. Restricting that question to the parity of its own exponent merges 2 and 8. Testing presence merges every positive power of the same prime. The [amended construction](../CONJECTURE.md) labels binary digits instead. Countably many binary questions give continuum many possible infinite sequences. Arbitrary exact real numbers cannot all receive distinct finite integer IDs.

The [disagreement bound](../README.md#5-a-sharp-worst-case-disagreement-bound) concerns each fixed pair in the limit. A different pair can still agree on any given finite prefix. A deployed classifier needs a finite stopping rule for the output it promises.

### 02. The first integer decision experiment

For a seven-segment digit reader with endpoint templates, an integer sum of weighted bit differences preserves squared Euclidean ranking and ties. Two templates compete only on segments where they differ. On those segments we can bound exactly how far the unread bits can move the decision.

| Synthetic readings | Cases | Mean planes of eight | Disagreements with reference |
| --- | ---: | ---: | ---: |
| Close to a clean digit | 10,000 | 1.0000 | 0 |
| Uniform brightness | 10,000 | 3.2385 | 0 |
| Ties between 1 and 4 | 256 | 8.0000 | 0 |

The [exhaustive test](../test_inference.py) checked all 15 nonempty sets of two-feature masks and all 64 pairs of three-bit readings. The proof assumes that each unread suffix can vary freely. That assumption becomes important for probability vectors.

### 03. Post-hoc encoding on a trained model

We froze a 32-unit hidden-layer classifier after training on 1,437 handwritten digits. All paths used the same ten binary32 probabilities per test image, after the floating-point forward pass and softmax. The [model audit](../applications/inference/frozen_digits.py) checked weights and biases byte for byte. No retraining or weight quantization occurred after freezing.

- The original and integer paths agreed on all 360 complete rankings. Both predicted 348 correct labels and made the same 12 mistakes.
- Raw payloads round-tripped for all 1,797 vectors. The ordering rule treats both signs of zero as equal, rejects nonfinite scores and breaks ties by original index.
- Sorting the scores required an order-preserving key. Exact Euclidean search required a separate construction that scales each finite binary32 value into units of 2⁻¹⁴⁹. Some scaled magnitudes can need 277 bits.

| Comparison | Mean leading bits | Maximum observed |
| --- | ---: | ---: |
| Winning class | 6.400 | 11 |
| Top three as a set | 7.911 | 18 |
| Complete ranking within an image | 11.203 | 18 |
| Distinguish all 3,600 different scores across images | One pooled comparison | 31 |

The maximum of 11 for the winner is sample-specific. Two adjacent scores can require 32 bits. These figures measure prefix depth after full keys were constructed.

### 04. Two ways retrieval can fail

Each query is a vector of ten probabilities. The candidate catalog contains the 1,437 training vectors. The reference chooses the nearest row by exact squared Euclidean distance, with the first catalog row winning ties.

**Changing the metric.** At full width, using raw Hamming distance instead of Euclidean distance changed **352 of 360** nearest rows. Scaled integer distance and a float64 Euclidean calculation selected the same rows for all 360 queries. The [rounding test](../test_posthoc.py) shows why that agreement need not hold on every input.

**Changing the query.** We kept the catalog and Euclidean metric fixed, retained the first t bits of each nonnegative binary32 query score and set all remaining bits to zero. We did not renormalize. Counts below are images whose result changed relative to the full query.

| Bits retained per score | Winning class | Complete ranking | Nearest catalog row |
| ---: | ---: | ---: | ---: |
| 11 | 0 | 68 | 326 |
| 18 | 0 | 0 | 156 |
| 31 | 0 | 0 | 0 |
| 32 | 0 | 0 | 0 |

The 18-bit row is the clearest counterexample to a common precision budget. Every class ordering survived while 156 nearest records changed. A matching truncated result for one completion does not prove that every possible completion agrees.

### 05. Certifying the nearest record from a prefix

For each query coordinate, use the prefix to find the smallest and largest compatible binary32 values in [0, 1]. Their Cartesian product is a box. Keep the catalog exact. For candidate a and rival b, the difference in squared distances is affine in the query x because the common quadratic term cancels.

```math
D_b(x)-D_a(x)=\|b\|_2^2-\|a\|_2^2+2(a-b)\cdot x.
```

Minimize this expression for each rival. A positive minimum excludes that rival. Zero suffices when a precedes b in catalog order. The box minimum selects the lower endpoint for each positive coefficient and the upper endpoint for each negative one. These corners are attainable when suffixes vary independently.

**Extra information from normalization.** The ten probabilities sum to nearly one. We tested the additional assumption that the deviation is at most 2⁻²⁰, approximately 0.000000954. The largest observed deviation was about 0.000000216. This is an empirical check on these 360 outputs. A future producer needs a guaranteed bound or a fallback to the independent box.

Intersect the box with this sum interval. Starting at the lower corner, allocate increments in increasing order of coefficient. Fill negative-cost coordinates until the upper sum limit or their capacities are reached. If necessary, fill the remaining cheapest coordinates to reach the lower limit. Moving any available increment from a higher cost to a lower one can only improve the minimum. This continuous relaxation includes all admissible binary32 completions. Success proves the decision. Failure can be conservative.

| Assumptions | Mean depth | Median | Maximum | Certified by 11 bits | Certified by 18 bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent coordinates | 18.806 | 19 | 31 | 14 / 360 | 171 / 360 |
| Coordinates with a bounded sum | 12.158 | 12 | 31 | 159 / 360 | 355 / 360 |

The sum bound reduced mean certified depth by **35.35%** on this run. The largest depth stayed at 31. This comparison measures the effect of restricting possible inputs. It gives no energy or speed estimate.

**Method.** We reused the [frozen digit setup](../applications/inference/POSTHOC.md#reproduce-the-run) with seed 20270101. For each query we first computed its full exact winner offline. We searched nested prefixes from 0 to 32 bits for the first passing certificate, checked that depth and verified failure one step earlier when possible. We evaluated distance differences using exact integer units. This audit has access to the full answer. A streaming implementation must nominate its candidate from the available prefix and include that cost.

### 06. Can we find the answer before seeing the entire query?

**Yes, on the same 360 queries.** The [streaming reader](../applications/inference/prefix_search.py) receives ten bits at a time, one from each score. The catalog remains at full precision. We first check at eight planes and then after each additional plane. We chose eight using the earlier offline results. This is a follow-up on the same data.

1. Pick any point inside the current feasible region, using only the observed prefix. For independent coordinates we use the lower corner. For the sum band we raise coordinates in index order until the lower sum limit is met.
2. Find the nearest surviving row at this point. If a single record wins throughout the region, it must win here too.
3. Compare the provisional winner with every surviving rival using the bound in entry 05. Permanently remove a rival only when it loses throughout the region under the specified tie rule. Later prefixes shrink that region, so removed rows cannot return to contention. Even when the provisional winner changes, that earlier elimination remains valid.
4. Return the last remaining row, or use exact distances on the survivors at 32 bits. The audit computes the full reference answer separately after both readers return.

| Method | Correct nearest row | Mean depth | Mean distance evaluations | Mean pairwise bounds |
| --- | ---: | ---: | ---: | ---: |
| Direct exhaustive scan | 360/360 | 32 | 1,437 | 0 |
| Independent prefixes | 360/360 | 18.806 | 2,400.15 | 2,388.35 |
| Prefixes with sum constraint | 360/360 | 12.158 | 1,519.38 | 1,514.22 |

The two streaming depth histograms matched the offline audit. Total query planes fell from 6,770 to 4,377. The reduction is 2,393 / 6,770, or **35.35%** to two decimal places. The earlier 35.4% estimate used rounded mean depths. Only the sum constraint changed between the two streaming paths.

**The cost matters.** Both streaming implementations performed more distance calculations than one exhaustive scan, plus the pairwise bounds. These counts exclude the experiment’s reference search, input validation, plane construction and catalog preparation. The reader consumed fewer query bits. No hardware speedup has been established. A setting worth testing is a bandwidth-limited connection where a remote sensor can send successive planes on demand. Include round trips, headers, packing and computation.

**Reproduce.** Follow the [model setup](../applications/inference/POSTHOC.md#reproduce-the-run), then run from the repository root.

```bash
python -m unittest -v
python -m applications.inference.audit_search
```

The [audit](../applications/inference/audit_search.py) verifies that the generated queries obey the sum assumption and compares both readers against exact integer retrieval. The [tests](../test_prefix_search.py) include a stream that raises an error on any read past the promised prefix, exhaustive small suffixes and ties, and direct enumeration of bounded linear minima. All 24 repository tests passed on this run.

### 07. What to test next

1. Measure a fixed one-shot request followed by selective refinement against a full transmission. Account for packet overhead and additional round trips.
2. Establish a producer-specific error bound for normalization. Measure how the result changes with tolerance, model, class count and score calibration.
3. Compare against native argmax, stable sorting and optimized Euclidean retrieval. Include key formation, memory traffic, certificate checks, fallback and the producer in end-to-end costs. Report latency and joules per correct decision separately.
4. Preserve negative results, including workloads where the overhead exceeds the benefit. Keep decision agreement, classification accuracy and measured hardware costs separate.

### 08. What would cross a link?

We simulated a sensor sending ten binary32 scores to a receiver that owns the full catalog. We reused the same 360 queries and the sum bound in entry 05. For each query the sender packed the first t bits of all ten scores into a single byte string. The receiver unpacked these planes and called the prefix reader with its first check at t. A request for another plane triggered transmission of the entire suffix, packed separately. Each message was rounded up to a whole byte. All 360 final row indices matched the exhaustive reference under both policies.

| Initial bits per score | Initial bytes | Suffix bytes if requested | Requests | Total query bytes | Mean query bytes | Reduction from 40 bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 40 | 0 | 0 | 14,400 | 40.00 | 0% |
| 18 | 23 | 18 | 5 | 8,370 | 23.25 | 41.88% |
| 14 | 18 | 23 | 33 | 7,239 | 20.11 | 49.73% |

**Why the same prefix can support two different outcomes.** Setting the trailing bits to zero moved all 360 vectors outside the assumed sum band at both widths. At 18 bits it changed 156 nearest records. In 152 of those 156 cases, the receiver could already prove the correct answer from that same prefix and the sum constraint. Zero filling selects a point the sender could not have emitted under the stated contract. The certificate considers only compatible completions.

The 14-bit strategy saved 1,131 more payload bytes than the 18-bit strategy but required 28 more exchanges. If the fixed additional traffic per exchange exceeds about 40.4 bytes, the 18-bit strategy transmits fewer bytes overall under this simplified model. Both policies need a reliable sum bound, or the sender must signal exceptions and use a safe fallback. The counts exclude that signaling, framing, feedback, latency and computation. This is a payload simulation on the original data, with no physical network or power measurements.

### 09. Novelty review

**Verdict.** Substantial overlap with established methods. The specific experiment is a candidate systems contribution. No claim of priority for the underlying theory is warranted.

Searches covered the web and the academic literature, including arXiv full text. Query families included interactive nearest lattice point, functional compression, bit-serial nearest-neighbor search, spatial domination, uncertain ranking weights, bounded probabilities, and progressive transmission of softmax vectors.

| Closest work | Overlap | Relationship |
| --- | --- | --- |
| [Orlitsky and Roche, Coding for Computing (2001)](https://doi.org/10.1109/18.915643) and [Ma and Ishwar, Interactive Function Computation](https://arxiv.org/abs/0801.0756) | Substantial | Communicate enough to compute a function of distributed data. |
| [Vaishampayan and Bollauf, Interactive Nearest Lattice Point Search (2018)](https://arxiv.org/abs/1801.10491) | Substantial | Their two-dimensional protocol resolves ambiguous regions by exchanging binary digits until the nearest lattice point is determined. Our catalog is finite and arbitrary, with a query at one endpoint. |
| [Emrich et al., Spatial Domination, Theorem 1](https://arxiv.org/abs/2001.05581) | Substantial | Two fixed candidates and a rectangular query region give the independent-coordinate comparison in entry 05, apart from tie handling. |
| [Ciaccia and Martinenghi, Flexible Skylines, Theorem 4.1 (2020)](https://doi.org/10.1145/3406113) | Substantial | Tests whether one alternative dominates another for every allowed choice of linearly constrained weights. |
| [Givan, Leach and Dean, Bounded-parameter Markov decision processes (2000)](https://doi.org/10.1016/S0004-3702(00)00047-3) | Substantial for the optimizer | Prior use of sorted allocation of probability mass under interval limits to minimize a linear objective. |
| [BitNN](https://zenodo.org/records/10948272/files/BitNN_with_detailed_APPENDIX.pdf) and [Progressive Feature Transmission for Split Inference](https://arxiv.org/abs/2112.07244) | Partial for the complete protocol | The first prunes distance calculations with partial bits. The second stops feature uploads based on confidence. |

**Why constrained ranking is particularly close.** Let x be the query, a a catalog row, and C = 2 + ε. The vector w = (x, 1, C − 1 − sum(x)) / C has nonnegative entries summing to one. Prefix bounds and the normalization band become linear constraints on w. The row vector (2a, −‖a‖², 0) has weighted score (2a·x − ‖a‖²) / C. Maximizing that score exactly minimizes squared distance. A common shift and positive rescaling can place all row attributes in the unit interval without changing their order. Thus the continuous certificate is a constrained weighted ranking test, including with a sum tolerance. Ties still require the chosen index convention.

**Candidate contribution.** We did not locate a single source combining progressively transmitted binary32 probability prefixes, a model-specific normalization tolerance, exact nearest-record certification on an arbitrary finite catalog and selective suffix requests in this configuration. Confidence in priority for this combination is low to moderate. The prime labels do not affect operation counts.

**Next test.** Establish the producer contract or explicitly flag out-of-band vectors. Compare with a baseline that omits a redundant probability using normalization bounds and refines when necessary. Freeze the protocol on a calibration set and evaluate total traffic, latency and exact row agreement on independent models and datasets.

### 10. What distinguishes the implementation?

**Candidate systems contribution.** A sender transmits leading bits of a frozen model's existing binary32 probabilities. At the receiver, each prefix sets an interval for one query coordinate. The receiver intersects those intervals with a trusted bound on total probability, then tests whether one catalog row wins for all compatible completions. Only an unresolved query triggers a request for the remaining bits. Our two-packet implementation simulates the exchange in memory.

The distinguishing step to test is the receiver's use of normalization to suppress a second transmission. Changing prime labels to integer indices changes no result. The procedure assumes a remote catalog, since a sender that already has the catalog could compute and transmit a row index instead.

**Implementation search.** Searches of GitHub code, research papers and public patent descriptions located related implementations. [bitplane-ann](https://github.com/olanokhin/bitplane-ann) uses progressive bit planes for approximate candidate generation. [CertEx](https://arxiv.org/abs/2610.21325) uses certified exclusion to save distance computations on a GPU. [ProgressFTX](https://arxiv.org/abs/2112.07244) progressively sends features to a confidence threshold. [US20130336588A1](https://patents.google.com/patent/US20130336588A1/en) describes transmitting quantized projected descriptors for image search. The materials examined did not show the full sender and receiver above. This is a limited public search. Priority remains unconfirmed.

**Paired experiment.** We ran [the packed exchange](../applications/inference/audit_payload.py) on the same queries, toggling only the normalization constraint. Both receivers found the exact nearest row on every query at both widths. Both used a full suffix as the fallback. The counts cover query payload only.

| Initial width per score | Independent intervals, follow-ups | With normalization, follow-ups | Independent bytes | With normalization, bytes | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 300 | 33 | 13,380 | 7,239 | 45.90% |
| 18 | 189 | 5 | 11,682 | 8,370 | 28.35% |

**Width selection.** Using the first passing depth for each query, the [streaming audit](../applications/inference/audit_search.py) replayed each initial width from 8 through 32. The best independent policy used 10,980 bytes at either 20 or 23 bits. The best constrained policy used 7,239 bytes at 14 bits. That is **34.07% fewer query bytes** than the best independent policy in this family. These are in-sample minima. They differ from the 49.73% comparison against sending every complete vector. Neither percentage accounts for network overhead or the cost of enforcing the sum contract.

Run both audits after installing the optional dependencies in entry 06.

```bash
python -m applications.inference.audit_payload
python -m applications.inference.audit_search
```

For a confirmatory test, select widths on a separate calibration split and freeze them before evaluating new queries. Include a competing protocol that infers one omitted component from normalization constraints. Count feedback, framing, handling of out-of-band rows, latency and energy.

### 11. PNN/1 and a held-out comparison over TCP

The [standalone protocol](../protocol/README.md) now has a [wire specification](../protocol/SPEC.md), [reference sender and receiver](../protocol/pnn.py), [conformance tests](../protocol/test_pnn.py) and a [TCP benchmark](../protocol/benchmark.py). A sender checks the sum of each complete probability vector in integer units. If it falls outside the permitted band, the sender transmits the full vector. This removes the need to assume that every future vector obeys the empirical bound. The receiver still relies on the sender performing that check.

We calibrated the initial widths separately for BOX and SUM on disjoint calibration queries, then froze the widths. We included a competitor that omits one probability and requests it only if the sum constraint is insufficient. The reference for correctness used a separate exact calculation based on binary ratios. The implementation and benchmark were developed together. Independent third-party replication is still needed.

| Test workload | Queries | FULL bytes | OMIT bytes | BOX bytes | SUM bytes | SUM reduction vs FULL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wine | 36 | 756 | 612 | 608 | 567 | 25.00% |
| Digits | 160 | 7,840 | 7,200 | 5,746 | 4,495 | 42.67% |
| Blobs32 | 160 | 21,920 | 21,280 | 12,934 | 9,910 | 54.79% |

All 1,424 test transactions returned the reference index. A second run reproduced every non-timing field in the [per-query log](../protocol/results.csv). SUM requested a suffix on 33 of 356 queries. These are application bytes across both directions, including feedback and replies. Entry 08 used a different model, catalog and test split, and counted query payload alone.

**Negative finding.** FULL had the lowest median latency on all three workloads. SUM saved application bytes but spent additional time on exact bounds. We have no evidence yet for lower end-to-end latency on a constrained link, less energy consumption or lower hardware cost. The next test should emulate or measure real link rates, round-trip delays and packet overhead before selecting a deployment target.

### 12. Localhost latency investigation

We reproduced the slowdown on decoded queries without sockets and on requests that needed no suffix. The first receiver repeatedly solved constrained minimizations for rivals that could be excluded by a distance bound. See the [proof and latency audit](../protocol/LATENCY.md) and [paired results](../protocol/latency.csv).

A triangle-inequality screen and exact reuse of precomputed squared norms reduced the detailed check count from 42,577 to 279 per pass. In five paired passes median SUM round-trip latency fell by 71.9% on Wine, 82.4% on Digits and 78.5% on Blobs32. All 7,120 timed replies matched the independent reference, with unchanged refinement decisions. Optimized FULL still had the lowest median on all three workloads. The new screen stores one distance per catalog row. Larger catalogs and real bandwidth-limited links remain untested.
