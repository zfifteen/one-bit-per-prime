# Integer comparisons after a frozen floating-point model

**Application 01B · 1 January 2027 · Reproducible experiment**

[Inference track](README.md) · [Integer operations](posthoc.py) · [Model audit](frozen_digits.py) · [Tests](../../test_posthoc.py)

**Follow-up.** The [streaming experiment](../../research/NOTES.md#06-can-we-find-the-answer-before-seeing-the-entire-query) tests decisions with unread bits. The [standalone protocol](../../protocol/README.md) measures the bytes and latency of a client and server exchanging those bits over TCP.

## Part I. How much of a score decides the winner?

A trained network looks at a handwritten digit and produces ten scores. Suppose you only need to know which digit wins. How much of each score do you need to read?

We trained a small network once, made its weights and biases read-only, then compared the same outputs two ways. The first path sorted the original floating-point scores. The second read their stored bits and used integer comparisons. We checked every parameter byte again at the end.

**All 360 rankings agreed.** Both paths predicted the correct digit on 348 images and made the same 12 mistakes. The network still computed its usual probabilities, including softmax. The integer stage begins after that calculation.

### Three tasks, three answers

| Task | Method | Result on this run |
| --- | --- | --- |
| Preserve the stored output | Read each 32-bit word unchanged | Byte-for-byte round trip for all 1,797 output vectors |
| Rank the ten classes | Transform the words into ordered integer keys | All 360 full rankings matched, including the winner and top-three set |
| Find the nearest stored vector | Count bit differences between the original words | **352 of 360** nearest records differed from exact Euclidean search |
| Find the nearest stored vector | Compute squared distance with exact scaled integers | All 360 nearest records agreed with the float64 reference on this sample |

For retrieval we used each image's ten probabilities as its vector. We compared each of the 360 test vectors to 1,437 training vectors. A match means the same catalog row, even if several rows have the same digit label. These results concern one model, dataset and metric.

### How deep did the comparison go?

We inspected the ordered keys starting at the most significant bit. Each new bit can split a group of tied prefixes. For a top-three set, the only unresolved group that matters is the one crossing the boundary between third and fourth place.

| Decision | Mean prefix depth in bits | Maximum observed |
| --- | ---: | ---: |
| Winner | 6.400 | 11 |
| Top-three membership | 7.911 | 18 |
| Complete order within each image | 11.203 | 18 |
| Separate all 3,600 distinct scores across all test images | One pooled comparison | 31 |

**The decision determines the precision needed.** Two low scores from different images may be nearly identical without either affecting the winning class. A fixed 11-bit prefix worked for all winners here. Two adjacent scores can require all 32 bits. The program keeps reading when the prefix is inconclusive.

These are depths in a comparison of keys. The implementation reads complete words to build the keys, including the zero check. It measures neither physical memory savings nor faster inference. A hardware study should include this conversion and compare with native floating-point argmax, sorting and distance kernels using the [measurement protocol](README.md#hardware-protocol).

### Reproduce the run

The [integer routines](posthoc.py) and their tests use the Python standard library. From the repository root run

```bash
python3 -m unittest -v test_posthoc
```

For the model experiment use Python 3.12 and the optional dependencies below. The digit images ship with scikit-learn.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r applications/inference/requirements-audit.txt
python applications/inference/frozen_digits.py
```

The recorded run used CPython 3.12.16 and the [listed versions](requirements-audit.txt). We split the 1,797 digit images by class with a stratified 20% test set. Inputs were binary32 pixel values divided by 16. The classifier had one hidden layer of 32 units, a 400-iteration limit and tolerance 0.0005. Both the split and the model used seed 20270101. Numerical thread pools were limited to one thread. Training can vary by platform. The comparison paths always receive the same stored scores within a run.

**Use an existing model.** Skip the training fixture. For a native NumPy float32 matrix of shape (examples, classes), read a row using `scores.view(np.uint32)[i].tolist()`. Pass the resulting Python integers to `rank` or `top_set`. Keep the original column-to-class mapping and tie policy. For binary64 outputs use a binary64 implementation. Casting them to float32 would change the experiment.

## Part II. What each encoding guarantees

### A. Identity of finite tensors

A set of arbitrary exact real numbers can be uncountable, so it cannot in general be injected into positive integers or finite tuples of them. A stored tensor has a different domain. For a fixed shape, format and serialization order, d binary32 values have a 32d-bit payload. Concatenating the words is injective on payloads. Adding one to the unsigned integer represented by the fixed-width string gives a positive integer if desired. With varying schemas, encode the type, shape and order unambiguously as well.

Index plane t of column j by prime number p at zero-based index td + j, with t = 0 denoting the most significant bit. Use raw words for bit identity and the transformed words below for numerical order. Primes name positions. No prime arithmetic or offline dictionary of future outputs is needed.

Bit identity preserves signed zeros and NaN payloads. Numerical comparison has a different contract. The example treats the zeros as equal, rejects infinities and NaNs for ranking and distance, and uses the lowest original index to break ties. Deterministic extraction preserves the tensor that was emitted. It cannot make two separate forward passes produce identical tensors.

### B. Numerical order and exact prefix decisions

For a finite IEEE 754 binary32 word, replace negative zero with positive zero for comparison. If the sign bit is set, invert all 32 bits. Otherwise flip the sign bit alone. Interpret the result as unsigned. This is a standard radix sorting transformation.

**Why it works.** For nonnegative words, the biased exponent and fraction increase in numerical order, including the subnormal range. Negative words increase in magnitude as the corresponding number decreases. Complementing reverses that order. The transformed sign bit puts every negative value below zero and the nonnegative values. Stable descending integer sorting therefore preserves every finite numerical comparison and the specified ties.

Let the descending keys be K₁ through Kₙ. For distinct keys a and b the first differing bit occurs at the following depth, counting from one.

```math
s(a,b)=33-\text{bitlength}(a\oplus b).
```

The highest set bit of XOR is exactly the first disagreement from the left. The top-k membership test compares the prefixes of Kₖ and Kₖ₊₁. Once those differ, every member outranks every outsider regardless of the unread bits. The complete strict order requires the maximum depth over adjacent pairs. Equal boundary keys use all 32 bits under our policy and then the original index. Selecting every item needs zero bits.

[The implementation](posthoc.py) never needs to know the winning keys in advance. It partitions the unresolved group into ones and zeros, accepts any group lying entirely inside the requested set, and continues only with the group crossing the cutoff. The audit checks this procedure against independently sorted scores and uses the XOR formula to verify its depth. Full-order and pooled depths are offline diagnostics. The depth rule concerns strict prefix separation, without exploiting restrictions on admissible outputs.

For an adversarial pair, put the lower value first and compare words `0x3f800000` and `0x3f800001`. Their first 31 key bits agree. Stopping there and choosing the first position would reverse the result.

### C. Distance requires additional structure

An injective representation need not preserve neighborhoods. The binary32 encodings of 1, 2 and 4 are `0x3f800000`, `0x40000000` and `0x40800000`. The query 1 is closer numerically to 2. Its Hamming distances to 2 and 4 are eight and seven, respectively. The order-preserving transformation also leaves distance scale unconstrained.

For exact Euclidean comparison there is another integer construction. Every finite binary32 value is an integer multiple of the smallest positive subnormal. Let b be the sign bit, e the stored exponent and f the unsigned 23-bit fraction. Define

```math
U(x)=(-1)^b
\begin{cases}
f & e=0, \\
(2^{23}+f)2^{e-1} & 1\le e\le254.
\end{cases}
```

The subnormal formula gives the unit directly. For normal numbers, multiplying the significand by the power from the biased exponent gives the same scale. Thus

```math
x=2^{-149}U(x),\qquad
\|x-y\|_2^2=2^{-298}\sum_j (U(x_j)-U(y_j))^2.
```

The positive common factor cancels when ranking distances. Python integers prevent overflow. A single scaled magnitude can need **277 bits**. This is an exact reference calculation with substantial arithmetic costs. Cheap low-precision retrieval would require further evidence.

Exact geometry may even disagree with a rounded floating-point implementation. From the origin, the vectors (1, 2⁻¹⁴⁹) and (1, 0) have distinct squared distances, yet adding the tiny square to 1 in binary64 rounds back to 1. With the first vector listed first, a rounded tie and an exact comparison select different records. The [tests](../../test_posthoc.py) include this case. Reproducing a particular deployed kernel requires matching its rounding and tie behavior.

### References and boundaries

- [Oracle Numerical Computation Guide](https://docs.oracle.com/cd/E77782_01/pdf/E77791.pdf) describes IEEE binary formats, normal values and subnormal values.
- [NVIDIA CUB DeviceRadixSort](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_radix_sort.cuh) documents the sign-dependent transformations used for floating-point sorting.
- [NumPy array views](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.view.html) explain how the existing bytes can be interpreted with another dtype.
- [scikit-learn digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html) describes the handwritten digit data.

The research question is whether a device can exploit decision-specific prefix depth at lower total cost. The trained network, its floating-point forward pass and its probability calculation remain intact in this experiment.
