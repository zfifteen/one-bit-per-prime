![One Bit per Prime. Fine teal waves meet a row of gold dots on a midnight blue background.](assets/hero.webp)

# One Bit per Prime Achieves Maximal Worst-Case Distinguishing Power

**Featured application · [Post-hoc encoding for trained models](applications/inference/POSTHOC.md) · [PNN/1 protocol](protocol/README.md) · [Research notes](research/NOTES.md)**

**Can you switch to integer comparisons without retraining a neural network?** We took the 32-bit scores from a trained digit classifier and turned them into integers that preserve numerical order. The integer routine reproduced **all 360 class rankings** on the test set. Both methods recognized 348 digits and made the same 12 mistakes. Every weight and bias stayed byte-for-byte identical.

| What did the comparison need to decide? | Mean prefix depth (bits) | Maximum (bits) |
| --- | ---: | ---: |
| Which digit won? | **6.40** | **11** |
| Which three digits scored highest? | 7.91 | 18 |
| How did all ten digits rank? | 11.20 | 18 |

[Reproduce the experiment](applications/inference/POSTHOC.md#reproduce-the-run) · [Integer comparison code](applications/inference/posthoc.py) · [Explore integer inference](applications/inference/README.md)

The program reads each full score, then compares the integer keys from the leading bit onward. On average, **6.4 bits** settled the winner. The model still runs in floating point. Hardware speed and energy savings remain open questions.

**Can a server find the exact nearest record before the device finishes sending its scores?** [PNN/1](protocol/README.md) sends the leading bits first. The server requests the rest only when the missing bits could still affect its answer. In three local TCP benchmarks, the protocol matched exhaustive search on **356 of 356 held-out queries** while sending **25.0% to 54.8% fewer application bytes** than full transmission. A [follow-up optimization](protocol/LATENCY.md) cut median protocol latency by 72% to 82%. Sending full scores was still faster on localhost.

[Wire specification](protocol/SPEC.md) · [Run the socket demo](protocol/demo.py) · [Benchmark results](protocol/README.md#held-out-tcp-benchmark) · [Raw data](protocol/results.csv)

**Technical note · 1 January 2027** · [Part I. The idea](#part-i-the-idea) · [Part II. The mathematics](#part-ii-the-mathematics) · [Amended note](CONJECTURE.md) · [Run the examples](#run-the-examples)

> **Finding.** One yes-or-no question per prime can preserve every distinction made by countably many exact real measurements. The choice of questions matters. Reading just the parity of each prime exponent loses information. With a different assignment, every pair of distinct objects in a separable family can even disagree on exactly half the primes in the limit.

## Part I. The idea

### Can you tell 12 from 48?

Imagine someone picks a positive whole number. You get to ask one yes-or-no question for each prime number, starting with 2, 3, 5 and 7. What would you ask?

A natural first try is “Does this prime divide the number?” Try that with 12 and 48.

| Secret number | Factorization | Divisible by 2? | Divisible by 3? | Any other prime? |
| --- | --- | --- | --- | --- |
| 12 | 2² × 3 | Yes | Yes | No |
| 48 | 2⁴ × 3 | Yes | Yes | No |

You could keep asking forever and never find a difference. Asking whether each prime appears an odd number of times also fails. Two and four are both even.

The useful fact about prime factors is that **the full counts identify the number**. So how can a question that allows only two answers keep a count that might be a million?

### Let the primes label the questions

The simplest solution is to write the **number itself** in binary. Give the prime 2 the ones place, 3 the twos place, 5 the fours place and so on. Each question asks whether its digit is 1. Start on the right and keep adding zeros when you run out of digits.

| Number | Binary | 2 | 3 | 5 | 7 | 11 | 13 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1100 | 0 | 0 | **1** | **1** | 0 | 0 |
| 48 | 110000 | 0 | 0 | **0** | **0** | 1 | 1 |

The question labeled 5 tells them apart. It asks whether the fours digit is 1. We never needed to factor either number. Any endless list of distinct labels would work.

### Can we keep the prime factor counts too?

Write the counts in binary. The count of 2 in 12 is two, written as 10 in binary. The count of 2 in 48 is four, written as 100. Read each count from the right, starting with the ones place. Fill missing places with zeros.

This second scheme uses the first six labels as follows. Part II gives the rule for all the remaining labels.

| Label | Which digit do we read? | 12 | 48 |
| ---: | --- | ---: | ---: |
| 2 | Ones digit of the count of 2 | 0 | 0 |
| 3 | Twos digit of the count of 2 | **1** | **0** |
| 5 | Ones digit of the count of 3 | 1 | 1 |
| 7 | Fours digit of the count of 2 | **0** | **1** |
| 11 | Twos digit of the count of 3 | 0 | 0 |
| 13 | Ones digit of the count of 5 | 0 | 0 |

The question labeled 3 tells the numbers apart. It asks about the count of 2. That small change is the key assumption behind the result.

If each prime can ask only about its own count, the original conjecture fails. If the labels can carry questions about other counts, there is room for every digit.

### What about a measurement with endless decimal places?

Suppose a sensor gives you an exact real number. Ask whether it exceeds 0, then whether it exceeds 1, then ask similar questions for every fraction, including negative ones. Choose a fixed list that eventually reaches every fraction.

Between any two different readings there is a fraction. The question about that fraction must get different answers. You can use the same trick for a whole list of sensors by taking turns among them so that every question eventually gets asked.

There is a cost. **Every different pair has a question that separates it.** You might have to wait a very long time to reach that question. No fixed number of yes-or-no answers can identify every real number.

### Can we make the difference easier to spot?

The two rows of the factor-count example differ in just two places across the entire list. As the list grows, the fraction of disagreements goes to zero. A reader who misses both places cannot tell these two numbers apart.

There is another way to ask the questions. At each step, select a finite group of the original bits and ask whether the number of ones in that group is odd. Use the binary digits of the step number to select the group. Start counting steps at zero. The next table uses the factor-count bits.

| Step | Original positions selected, counted from zero | Answer for 12 | Answer for 48 |
| ---: | --- | ---: | ---: |
| 0 | None | 0 | 0 |
| 1 | 0 | 0 | 0 |
| 2 | 1 | **1** | **0** |
| 3 | 0 and 1 | **1** | **0** |
| 4 | 2 | 1 | 1 |
| 5 | 0 and 2 | 1 | 1 |
| 6 | 1 and 2 | **0** | **1** |
| 7 | 0, 1 and 2 | **0** | **1** |

Four differences in eight answers. The same rule works for every pair of different inputs. Pick a position where the two rows differ. Pair each question that uses this position with the same question leaving it out. The answers agree on one question and disagree on the other.

**In the long run, every distinct pair disagrees half the time.** No binary rule can guarantee a higher long-run fraction for every pair in an infinite collection. That statement allows each question to combine several bits. A question restricted to data from a single prime faces a different problem.

### How many bits does a decision need?

A display reader measures the brightness of seven segments. Each reading has eight bits. Can it name the digit before it reads all eight bits from every segment?

The [inference research track](applications/inference/README.md) shows how to stop as soon as every possible value of the unread bits gives the same answer. In the experiment, the reader needed just the first bit from each segment for 10,000 readings close to clean digits. On 256 deliberately tied readings it needed every bit. The proof explains when the decision is final. The hardware experiment asks whether checking that condition saves energy.

### Can the same bits find the nearest match?

In the [frozen model experiment](applications/inference/POSTHOC.md), the leading 11 bits of each ordered score were enough to pick the winner on every image. Separating all 3,600 scores across images took 31 bits. A close race between two low scores can affect their order without changing the winner.

Now ask which of 1,437 stored examples lies closest to a new image’s ten scores. Counting differing bits in the original floating-point words changed the nearest example on **352 of 360 queries** compared with exact Euclidean distance. Scaling the scores to exact integers and comparing squared distances agreed with the double-precision search on all 360 queries. Those integers can be much wider than the original scores.

The primes label the bit positions. The comparison rule supplies the guarantee. To preserve a ranking, choose an encoding that keeps the scores in numerical order. To preserve a nearest match, check that the rule respects the distance you care about.

### Run the examples

With Python 3.10 or newer, run these commands from the repository directory. The examples use only the standard library.

```bash
python3 probes.py
python3 -m unittest -v
```

The [demonstration](probes.py) prints both rows, the two failed tests and the disagreement counts. The [tests](test_probes.py) check round trips, rational thresholds and the counting argument on finite examples. The proofs below cover the infinite cases.

## Part II. The mathematics

### 1. Status and exact scope

The [amended January conjecture](CONJECTURE.md) proposes that a countable family of binary predicates indexed by primes achieves maximal distinguishing power. Two earlier local predicates fail on the positive integers. We give an existence theorem for the amended claim and a separate optimization theorem. The arguments are elementary applications of established set theory and coding theory. They have not been checked in a proof assistant.

We work in ZFC. Let $\mathcal{O}$ be a set of objects, taking equivalence classes first if equality is meant up to isomorphism. Write $`\mathbb{N}=\{0,1,\ldots\}`$ and enumerate the primes in increasing order as $`p_0=2,p_1=3,\ldots`$. A probe family is a map

```math
\Phi:\mathcal{O}\longrightarrow\{0,1\}^{\mathbb{P}},
\qquad \Phi(x)_{p_j}=P_{p_j}(x).
```

A measurement family $\Psi:\mathcal{O}\to\mathbb{R}^{I}$ is an arbitrary map. The adjective *real-valued* specifies a codomain. Continuity would require a topology and adds a substantive restriction.

### 2. What does a measurement distinguish?

For any map $F$ on $\mathcal{O}$ define its indistinguishability relation and its maximum injective subset size by

```math
\begin{aligned}
x\sim_F y &\iff F(x)=F(y), \\
s(F)&=\max\{|A|: A\subseteq\mathcal{O},\ F|_A\text{ is injective}\}.
\end{aligned}
```

Selecting one representative from each nonempty fiber gives $`s(F)=|F(\mathcal{O})|`$. The axiom of choice justifies this selection in full generality. Two maps preserve precisely the same pairs when their fiber relations coincide. Equality of $s$ alone is weaker.

For example, on $`\{0,1,2,3\}`$ the functions $n\mapsto n\bmod 2$ and $n\mapsto\lfloor n/2\rfloor$ both have score two. The first separates 0 and 1, while the second identifies them. Even $`s(F)=|\mathcal{O}|`$ can coexist with collisions on an infinite domain, as $\lfloor n/2\rfloor$ on $\mathbb{N}$ shows.

An injective $\Phi$ separates every pair that any $\Psi$ separates. They separate **exactly** the same pairs if and only if $\Psi$ is also injective. A constant measurement supplies an immediate counterexample to unconditional equivalence.

### 3. The exact capacity of a prime-indexed family

**Theorem 1.** A binary prime-indexed family with the same fibers as $F$ exists if and only if

```math
|F(\mathcal{O})|\leq 2^{\aleph_0}.
```

In particular, a separating family exists exactly when $`|\mathcal{O}|\leq 2^{\aleph_0}`$.

**Proof.** The primes are countably infinite, so the set of binary response sequences has cardinality $`2^{\aleph_0}`$. If $F$ and $\Phi$ have identical fibers, the assignment $F(x)\mapsto\Phi(x)$ is well defined and injective on the image of $F$. Conversely, choose an injection $c$ from that image into the binary response sequences and put $\Phi=c\circ F$. Injectivity of $c$ makes the fibers identical. Take $F$ to be the identity for the last assertion. $\square$

This gives the precise boundary even for an uncountable measurement index set $I$. For instance, the set of all subsets of $\mathbb{R}$ cannot be separated by countably many bits, by Cantor's theorem. One invariant valued in an unrestricted codomain could already be the identity on that set. Counting invariants without bounding their ranges is insufficient.

**Constructive version for real coordinates.** Enumerate the rational numbers as $`(q_k)_{k\geq 0}`$. For a countable family of real readings $`(f_i)_{i\geq 0}`$ use the Cantor pairing bijection

```math
\pi(i,k)=\frac{(i+k)(i+k+1)}{2}+i,
\qquad
P_{p_{\pi(i,k)}}(x)=\mathbf{1}\{f_i(x) > q_k\}.
```

The pairs with $i+k=s$ occupy consecutive indices starting at $s(s+1)/2$. These intervals partition $\mathbb{N}$. If two readings differ at coordinate $i$, a rational strictly between them witnesses a differing bit. Conversely, equal readings give equal bits. A finite family can be padded with constants. Exact comparison with a rational is a mathematical predicate and may be undecidable from a particular representation of a real.

**Direct integer construction.** For $n\in\mathbb{N}$ and $j\geq 0$ set

```math
P_{p_j}(n)=\left\lfloor\frac{n}{2^j}\right\rfloor\bmod 2,
\qquad
n=\sum_{j\geq 0}2^j P_{p_j}(n).
```

The sum has finite support. Uniqueness of binary expansion proves injectivity. This is the amended note's construction with indices starting at zero. Composing with an injection into $\mathbb{N}$ treats any countable set. No prime factorization enters this proof.

### 4. What unique factorization supplies

The multiplicative monoid of positive integers is the free **commutative** monoid on the primes. The valuation vector is a finitely supported sequence of natural numbers.

```math
n=\prod_{i\geq 0}p_i^{e_i(n)},
\qquad e_i(n)=v_{p_i}(n),
\qquad e_i(mn)=e_i(m)+e_i(n).
```

**Proposition 2.** No family of the form $`P_{p_i}(n)=h_i(e_i(n))`$, with each $`h_i:\mathbb{N}\to\{0,1\}`$ arbitrary, separates all positive integers.

**Proof.** Fix $i$ and restrict to $`1,p_i,p_i^2`$. Every coordinate other than $i$ is constant on this triple. The remaining bit has only two values. At least two inputs coincide under the full map. $\square$

The support predicate identifies integers with the same radical. The parity predicate identifies integers whose ratio is a square in the positive rationals. Both separate square-free positive integers. More generally, a coordinatewise construction on a full product of allowable exponents with finite support works exactly when each allowed exponent set containing zero has at most two elements and its local predicate is injective on that set. Necessity follows by varying one coordinate at a time.

**Corrected encoding.** Assign a different prime label to each digit of each exponent, with the same pairing function used above.

```math
b_{\pi(i,k)}(n)=\left\lfloor\frac{e_i(n)}{2^k}\right\rfloor\bmod 2,
\qquad
e_i(n)=\sum_{k\geq 0}2^k b_{\pi(i,k)}(n).
```

Every sum is finite for integer inputs. The digit expansion recovers each exponent, and unique factorization recovers the integer, including 1 from the all-zero word. Equivalently, the square-free integer below records the positions of the ones.

```math
E(n)=\prod_{j:\,b_j(n)=1}p_j.
```

For 12 the occupied positions are 1 and 2, giving $E(12)=15$. For 48 the positions are 2 and 3, giving $E(48)=35$. Every square-free integer decodes uniquely, so $E$ is a bijection onto the square-free positive integers. The encoding does not preserve multiplication. Binary carries prevent this, as $E(2)^2=4$ but $E(4)=3$.

The countably many **finite** signatures suffice for integers and finite tuples with a fixed or encoded length. For a finite simple graph up to isomorphism, one can encode its vertex count and the lexicographically least upper-triangular adjacency word over all vertex labelings. Arbitrary real data generally require **infinite** signatures. Countability of the label set supports Theorem 1. Unique factorization supplies the particular arithmetic representation here.

### 5. A sharp worst-case disagreement bound

Full separation permits a pair to differ at a single prime. To measure how frequently pairs differ, define the lower disagreement density and its worst case over fixed pairs by

```math
d_N(x,y)=\frac{1}{N}\sum_{j=0}^{N-1}
\mathbf{1}\{P_{p_j}(x)\ne P_{p_j}(y)\},
```

```math
\Delta(\Phi)=\inf_{x\ne y}\liminf_{N\to\infty}d_N(x,y).
```

**Theorem 3.** For every infinite $\mathcal{O}$ with $`|\mathcal{O}|\leq 2^{\aleph_0}`$, the maximum of $\Delta(\Phi)$ over unrestricted binary probe families is $1/2$. There is a single family for which every distinct pair has limiting disagreement exactly $1/2$.

**Construction.** Start with any separating binary sequence $b(x)$ from Theorem 1. Write $`j_k`$ for digit $k$ of $j$ in base two, least significant first. At the prime with index $j$, evaluate

```math
P_{p_j}(x)=\left(\sum_{k\geq 0}j_k b_k(x)\right)\bmod 2.
```

Only finitely many digits of $j$ are nonzero. The first $2^m$ questions evaluate all binary linear forms on the first $m$ source bits. This is the finite Hadamard code in a compatible order. At index $2^k$ the output equals source bit $k$, so recovery is explicit.

**Lower bound for every prefix length.** For $x\ne y$ let $r$ be the least differing source position. Within each aligned block of $2^{r+1}$ indices, pair positions by flipping digit $r$. The difference of the two answers changes by one modulo two in each such pair. Exactly one member registers a disagreement. Complete blocks therefore contribute exactly half. A final partial block gives

```math
\left|d_N(x,y)-\frac12\right|\leq\frac{2^r}{N}.
```

For each fixed pair the right side tends to zero, establishing an ordinary limit through all prefix lengths.

**Upper bound.** Choose any $M\geq 2$ distinct objects. If $t$ of their answers are one in a column, exactly $t(M-t)\leq M^2/4$ unordered pairs differ there. Averaging over the first $N$ columns gives the binary Plotkin counting bound

```math
\frac{2}{M(M-1)}\sum_{b > a}d_N(x_a,x_b)
\leq\frac{M}{2(M-1)}.
```

The average of finitely many lower limits is at most the lower limit of their averages. Some fixed pair thus has lower density at most $M/(2(M-1))$. Let $M$ tend to infinity to obtain $\Delta(\Phi)\leq 1/2$. The construction attains the bound. $\square$

**The order of quantifiers matters.** For every finite $N$, infinitely many objects compete for at most $2^N$ answer strings. Consequently every binary family on an infinite domain satisfies

```math
\liminf_{N\to\infty}\inf_{x\ne y}d_N(x,y)=0.
```

The pair witnessing failure can change with $N$. The positive result fixes the pair first. It gives no uniform finite deadline for identification.

### 6. Boundaries and research directions

- **Locality.** The index $`p_j`$ labels a question. Theorem 3 allows that question to combine several coordinates. It gives no density guarantee for a prescribed local statistic such as a threshold on a Hecke eigenvalue at the same prime. The prime-indexed Hadamard construction and the arithmetic problem have different hypotheses.
- **Topology.** On a connected topological space, every continuous map into the discrete set of two bits is constant. Even the interval $[0,1]$ cannot be separated this way. Rational threshold probes avoid this restriction by allowing discontinuities.
- **Computation.** Existence of an injection gives no complexity bound. A finite description, an effective encoder and a stopping rule for equality are separate requirements. For finitely presented groups, a presentation and its abstract isomorphism class are different choices of object.
- **Independent analysis.** Formalize the integer round trip, then the aligned-block count. For a query-complexity variant, restrict each question to a finite range of source positions near its index. Which growth rates of that range permit positive disagreement density?

The original motivation also touches logical entropy and Kolmogorov complexity. The former weights distinguished pairs by a probability distribution. The latter measures description length relative to a machine. The separation relation and the density above use neither a probability model on the objects nor a description-length objective.

### 7. References

1. [Fundamental Theorem of Arithmetic](https://mathworld.wolfram.com/FundamentalTheoremofArithmetic.html), Wolfram MathWorld. Uniqueness of the finite exponent vector.
2. [Countability and Real Numbers](https://web.cs.unlv.edu/larmore/Courses/CSC456/S22/Handouts/reals.pdf), University of Nevada, Las Vegas. Countability and cardinality of real-valued data.
3. [Hadamard code](https://errorcorrectionzoo.org/c/hadamard), The Error Correction Zoo. Evaluation of binary linear forms and the distance of each finite block.
4. [Plotkin bound, Problem 2](https://courses.grainger.illinois.edu/ece563/fa2022/HW4Sol.pdf), University of Illinois Urbana-Champaign. A finite-code bound underlying the density argument.
