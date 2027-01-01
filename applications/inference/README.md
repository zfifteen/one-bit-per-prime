# Inference-time hardware reduction via prime-indexed binary separation

**Application 01 · 1 January 2027 · Research proposal with a tested reference implementation**

[Separation theorem](../../README.md#part-ii-the-mathematics) · [Experiment](digits.py) · [Exhaustive tests](../../test_inference.py) · [Hardware protocol](#hardware-protocol)

**Research question.** Can a device stop reading a model's output as soon as the remaining bits cannot change its decision? For a specific class of nearest-prototype classifiers, we can prove exactly when to stop. Whether doing so reduces latency or energy on a particular device remains open.

**Two experiments.** Start below for a seven-segment reader with integer inputs. For an already trained network, see [Application 01B · Integer comparisons after a frozen floating-point model](POSTHOC.md). Its integer keys matched every class ranking on 360 test images. Plain Hamming search changed the nearest record on 352 of them.

**From model to network.** The [PNN/1 communication protocol](../../protocol/README.md) implements an exact nearest-record request using the existing model scores. The [running research notes](../../research/NOTES.md) cover the transition from bit counts to measured TCP application traffic.

## Part I. A display reader that knows when to stop

Imagine a camera aimed at a digital meter. An earlier stage locates the display and reports seven brightness readings, one per segment. Each ranges from 0 to 255. The final stage picks the digit whose ideal pattern is closest to those readings. A lit segment has ideal brightness 255 and a dark segment has ideal brightness 0.

The digits 1 and 4 share two lit segments. A 4 also lights up the upper left and the center. When comparing these two digits, the other five readings cancel out. Only the two extra segments matter.

| Upper left | Center | Sum | Closer of 1 and 4 |
| ---: | ---: | ---: | --- |
| 170 | 120 | 290 | 4 |
| 170 | 85 | 255 | Tie, so choose 1 |
| 170 | 40 | 210 | 1 |

Why 255? Changing the two ideal values from 0 to 255 makes the total squared error smaller exactly when the two readings add up to more than 255.

In the first row, reading just the top two bits of both values tells us their sum is at least 128 + 64 = 192. That still leaves room for either digit. After **three bits** per value, their minimum sum rises to 160 + 96 = 256. The remaining five bits cannot save digit 1. We can end that comparison.

To choose among all ten digits, we must rule out every rival. The program does this with integer operations. It reads one **bit plane** at a time, meaning the same bit position from all seven readings. It starts with the most significant bit.

### Reproduce the experiment

Run from the repository root with Python 3.10 or newer. The program uses the standard library and generates all inputs locally.

```bash
python3 applications/inference/digits.py
python3 -m unittest -v test_inference
```

The [program](digits.py) checks two implementations against an independent sum of squared differences. One reads all eight planes. The other stops at the first certified decision. A mismatch raises an error.

| Synthetic input group | Cases | Decisions differing from reference, either implementation | Planes consumed / available | Mean planes |
| --- | ---: | ---: | ---: | ---: |
| Near an ideal digit | 10,000 | 0 | 10,000 / 80,000 | 1.0000 |
| Uniform brightness | 10,000 | 0 | 32,385 / 80,000 | 3.2385 |
| Ties between 1 and 4 | 256 | 0 | 2,048 / 2,048 | 8.0000 |

**Protocol.** These counts were obtained with CPython 3.12.16 and seed 20270101. For each digit, 1,000 independent draws use values 0 to 63 on dark segments and 192 to 255 on lit segments. The second group draws each value uniformly from 0 to 255. The final group fixes the two right segments at 255, sets the upper left and center to complementary values summing to 255, and leaves the rest dark. It covers every split of that sum. The lowest digit wins a tie.

The first group always matches a valid template in the first plane, so one plane suffices by construction. In the last group, the lower bits can break the tie until the final plane arrives. These inputs deliberately test both extremes. The counts measure agreement with a specified decision rule. Accuracy on photographs, recognition of invalid displays and battery life require separate experiments.

**What the device actually read matters.** The Python example already holds all seven bytes in memory. It forms planes on demand. Its plane count measures how much information the classifier consumes from that stream. A real reduction in input traffic requires hardware or a producer that can supply planes independently.

## Part II. From separation to a certified decision

### What survives the reduction?

The [original result](../../CONJECTURE.md) says that suitable binary questions can separate every pair in the stated domain. The new application requires a condition on the deployed function.

Let E encode an input and F return the required output. A decoder G with F(x) = G(E(x)) exists on the image of E **if and only if** any two inputs with the same code have the same required output. Necessity follows by applying G. For sufficiency, assign each code the common output of its preimages. This construction gives no runtime bound.

This criterion changes the engineering target. An exact label can require far less information than an exact embedding. For a fixed ordering of probes, a prefix suffices for a particular input precisely when every admissible completion returns the same output. A finite catalog of M distinct identities can be assigned compact IDs using the ceiling of log₂ M bits. An arbitrary fixed encoding may need a longer prefix. An infinite domain can have no uniform finite identity prefix.

An injective code alone also leaves geometry unconstrained. Query 3 is closer to 4 than to 1 on the number line. Its three-bit code 011 differs from 100 in three places and from 001 in one place. Ordinary Hamming search reverses the ranking. The next construction supplies the missing relation between bits and distance.

### Exact integer classification for endpoint prototypes

Let each of d features be an unsigned B-bit integer. Set L = 2ᴮ − 1. Class i has a d-bit mask mᵢ and ideal feature vector Lmᵢ, with coordinates either zero or L. The reference chooses the smallest index minimizing squared Euclidean distance. Each feature has the same scale and weight.

For input x, let Xₖ pack bit k of all features into a word, counting the least significant bit as zero. Assign the bit of feature j in plane k to the prime of zero-based index (B − 1 − k)d + j. This orders the first Bd questions by decreasing significance. The labels need no prime generation. The finite order here differs from the general integer example in the main note.

For a single reading v and target bit m, the absolute difference is v for m = 0 and L − v for m = 1. Complementing all B bits computes L − v. Thus the following two identities hold, where H counts differing bit positions and D is squared Euclidean distance.

```math
C_i = \sum_{k=0}^{B-1}2^k H(X_k,m_i)
    = \sum_{j=0}^{d-1}|x_j-Lm_{ij}|.
```

```math
D_i = \sum_{j=0}^{d-1}(x_j-Lm_{ij})^2
    = L C_i + \sum_{j=0}^{d-1}(x_j^2-Lx_j).
```

**Proof.** Substitute m = 0 and m = 1 into the coordinate formula. The last sum is independent of i and L is positive. The costs therefore preserve every ordering and tie. XOR, population count, shifts, addition and integer comparison suffice to choose the winner. The argument relies on endpoint prototypes. It does not cover arbitrary real centroids.

### Exactly when is a prefix decisive?

Suppose r low planes remain unread and Aᵢ is the partial cost using only the high planes with their original weights. Write R = 2ʳ − 1. Choose a as the smallest index of minimum partial cost. For any rival b, the least possible final advantage of a is

```math
\min_{\text{suffixes}} (C_b-C_a)
= A_b-A_a - R H(m_a,m_b).
```

On coordinates where the templates agree, every suffix contributes equally to both costs. On each differing coordinate, the suffix can favor b by at most R. Choosing each unread bit to match b attains the bound simultaneously on those coordinates. The formula assumes all suffixes are admissible.

**Stopping rule.** Return a if the displayed minimum is positive for every rival with a smaller index and nonnegative for every rival with a larger index. Otherwise read another plane. At full width just select the minimum with the stated tie rule.

**Why this is the earliest safe stop for this order.** A suffix matching a everywhere ensures that a wins. If any rival fails the test, a suffix matching that rival forces a different winner, possibly a third class. Both completions have the observed prefix. No algorithm seeing only those planes can certify a unique decision earlier under the same assumptions. Restricted sensor values or a different order of questions can change that conclusion.

The [tests](../../test_inference.py) enumerate all 15 nonempty subsets of the four two-feature masks. For every set they evaluate all 64 pairs of three-bit readings, group the outcomes by every prefix including the empty one, and check both directions of the stopping rule. They also test ties, duplicate templates, truncated streams and the Hamming counterexample.

### Hardware protocol

The hypothesis is that early termination can lower **energy per correct decision** on a device receiving bit planes on demand. The direct integer baseline may win, especially when a device reads whole bytes cheaply.

1. Freeze the same inputs, digit order, tie rule, clock, compiler settings and batch size. Run a floating-point squared-distance baseline, a direct integer absolute-distance baseline, the full weighted bit-plane scan and the certified scan. Include a control that simply indexes bits by integers. Relabeling alone should change no output or operation count.
2. Use the same integer oracle for every path. For seven 8-bit features the maximum absolute cost is 1,785 and maximum squared cost is 455,175. Use at least 16 bits for absolute costs and signed differences here and 32 bits for squared sums. Count certificate checks, mask comparisons, packing and any tables. The prototype distances can be precomputed.
3. Measure both byte-packed and plane-streamed inputs. Report setup cost, median and 95th percentile latency, bytes transferred, peak RAM, code size and joules per correct decision. Include the producer and transfer in a second end-to-end measurement. Inspect the compiled decision kernel for floating-point instructions and software floating-point calls before claiming operation on a device without an FPU.
4. Use repeated, interleaved trials on the same target. Publish the board, compiler, measurement method, raw readings and uncertainty intervals. Include held-out meter images with labels, low contrast, damaged segments and the adversarial tie cases. Keep reference agreement separate from agreement with human labels.
5. Reject exact equivalence on any mismatch. Claim a hardware benefit only for a measured target and workload where total cost improves against the strongest applicable baseline at matched accuracy. If the certified version consumes more energy, report that result.

### Scope and next experiments

| Application | What a binary stage can do | What still needs to be established |
| --- | --- | --- |
| Classification | Compare existing IDs or implement a proven decision rule like the one above | Producing the ID or features may dominate inference. A top-1 label cannot supply calibrated probabilities. |
| Retrieval | Compare canonical records exactly or search with a justified metric | For learned codes, measure ranking changes and recall at k against the original search. |
| Edge deployment | Run the demonstrated decision stage with integer arithmetic | Quantization, acquisition, memory, model size and upstream compute determine whole-device feasibility. |
| Formal verification and integrity | Compare canonical byte sequences to a trusted reference | Equality alone establishes neither validity of a proof nor authenticity of an artifact. |
| Simulation | Detect identical states under a specified serialization | Specify rounding, tolerances and physical equivalence before equating states. |

For a fixed classifier, chart the fraction of inputs certified after each plane. Next, learn a probe order on a training split, freeze it and test whether held-out inputs need fewer bits at identical decisions. A learned code that changes decisions belongs in an approximate track with an explicit error budget. Discrete optimization during training is a further, independent research question.

### Related work

- Jacob et al., [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877), CVPR 2018. A route to integer inference that addresses quantization during training.
- Umuroglu, Rasnayake and Själander, [BISMO](https://arxiv.org/abs/1806.08862), 2018. Bit-serial matrix arithmetic on reconfigurable hardware.
- Wang et al., [A Survey on Learning to Hash](https://arxiv.org/abs/1606.00185). Background on codes designed for similarity search.

The contribution here is a reproducible case study connecting the separation question to a precise stopping condition. The experiment makes no priority claim for integer inference or bit-serial computation.
