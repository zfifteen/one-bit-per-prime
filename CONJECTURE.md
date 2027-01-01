# One Bit per Prime Achieves Maximal Worst-Case Distinguishing Power

**Technical note · 1 January 2027 · Amended for independent analysis**

[Read the proofs](README.md#part-ii-the-mathematics) · [Reproduce the examples](README.md#run-the-examples)

## Abstract

A countably infinite list of binary questions can separate any set of objects that admits a countable family of separating real-valued invariants. Index the questions by the primes. An injective binary family attains maximal pairwise separation because no measurement can distinguish more than all distinct pairs. Unique factorization gives one possible implementation for integers. The general statement uses only the countability of the indices and the size of the measurement image.

## 1. Setup

Let $\mathcal{O}$ be a set of objects with a specified notion of equality. If the problem concerns equivalence classes, take the quotient before defining the probes. Write $`p_0,p_1,\ldots`$ for the primes in increasing order.

A binary family $\Phi$ associates to $x$ one bit $`P_p(x)`$ at each prime $p$. A real measurement family $\Psi$ takes values in $\mathbb R^I$. A family separates a pair if its output differs on that pair. It separates the set if it separates every distinct pair.

## 2. Amended conjecture

If $\mathcal{O}$ admits countably many separating real-valued invariants, then some map

```math
\Phi:\mathcal{O}\longrightarrow\{0,1\}^{\mathbb{P}}
```

is injective. Such a map distinguishes at least every pair distinguishable by any real measurement family, including an uncountable family of readings. Two separating families agree on which pairs are distinguished. An arbitrary constant measurement can distinguish fewer pairs.

Theorem 1 of the [analysis](README.md#part-ii-the-mathematics) proves this statement and gives its exact cardinality boundary. Theorem 3 treats a stronger, distinct question about the frequency of disagreements.

## 3. Corrected construction

For a nonnegative integer $n$, assign its least significant binary digit to the first prime, its next digit to the second prime, and so on.

```math
P_{p_j}(n)=\left\lfloor n/2^j\right\rfloor\bmod 2.
```

The reconstruction formula $`n=\sum_{j\geq 0}2^j P_{p_j}(n)`$ proves injectivity. For example, 2 and 8 have their single one at the labels 3 and 7 respectively. The labels record positions in the binary expansion.

For a countable collection of real-valued invariants, assign a prime to each pair consisting of an invariant and a rational threshold. Ask whether the reading exceeds that threshold. Distinct real numbers admit a rational strictly between them. Hence a countable family suffices to retain every original distinction.

## 4. Scope and correction record

The first draft suggested storing the parity or the presence of each prime exponent. The correction below incorporates the counterexample and indexing proposal supplied by Grok during review.

| Earlier proposal | Counterexample | Amended statement |
| --- | --- | --- |
| Store exponent parity | 2 and 8 both have an odd exponent of 2 | Parity retains only the exponent modulo two. |
| Store prime presence | All positive powers of any one prime have the same support | Presence recovers the radical. |
| Use unique factorization to justify general existence | Direct binary expansion works without factoring | The primes supply countably many labels. |
| Compare families by the largest injective subset alone | Two partitions can have the same number of classes but different members | Compare the actual pairs each map separates. |

Both original predicates are injective on square-free positive integers. If factor counts are the preferred input, the construction in Part II assigns each digit of each exponent a separate label.

The result permits infinitely many answers. It does not give a finite identification deadline, computable probes for arbitrary objects, or a universal encoding of sets larger than the continuum. For example, the power set of the real numbers is too large.

## 5. Independent analysis

The [reference implementation](probes.py) and [test suite](test_probes.py) provide exact finite examples. Further work can formalize the reconstruction identities, analyze restricted query budgets, and compare pair separation with probability-weighted logical entropy and algorithmic description length.

**Central observation.** Countably many questions can have uncountably many complete answer sequences. The freedom to choose which question each prime asks is essential.
