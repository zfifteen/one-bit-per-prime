"""One bit per prime. Python 3.10+, standard library only.

A column index j denotes the j-th prime, starting with p_0 = 2. No prime
generation or integer factorization is needed. Finite words use a sparse
representation: the set of indices whose answers equal one.
"""
from fractions import Fraction
from math import isqrt

Word = frozenset[int]


def natural(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def pair(i: int, k: int) -> int:
    """Rank a pair in the order (0,0), (0,1), (1,0), (0,2), ..."""
    total = natural(i) + natural(k)
    return total * (total + 1) // 2 + i


def unpair(position: int) -> tuple[int, int]:
    """Invert the triangular ranking with exact integer arithmetic."""
    total = (isqrt(8 * natural(position) + 1) - 1) // 2
    i = position - total * (total + 1) // 2
    return i, total - i


def encode_integer(n: int) -> Word:
    """Set the bit at label p_j exactly when digit j of n is 1."""
    return frozenset(j for j in range(natural(n).bit_length()) if (n >> j) & 1)


def decode_integer(word: Word) -> int:
    return sum(1 << natural(j) for j in word)


def encode_counts(counts: dict[int, int]) -> Word:
    """The input keys are zero-based prime indices, not prime values."""
    return frozenset(
        pair(natural(i), k)
        for i, exponent in counts.items()
        for k in encode_integer(exponent)
    )


def decode_counts(word: Word) -> dict[int, int]:
    """Return only positive exponents. Missing keys denote zeros."""
    counts = {}
    for position in word:
        i, k = unpair(position)
        counts[i] = counts.get(i, 0) + (1 << k)
    return counts


def local(counts: dict[int, int], *, parity: bool) -> Word:
    """Two historical predicates, retained for counterexamples."""
    return frozenset(i for i, e in counts.items() if (e % 2 if parity else e > 0))


def threshold(reading: Fraction, cutoff: Fraction) -> int:
    """An exact rational example of the threshold predicate."""
    return int(reading > cutoff)


def probe(word: Word, j: int) -> int:
    """Evaluate the parity of the digits selected by the binary mask j."""
    return len(word & encode_integer(j)) % 2


def row(word: Word, length: int, *, mixed: bool = False) -> str:
    return "".join(
        str(probe(word, j) if mixed else int(j in word))
        for j in range(natural(length))
    )


def differences(left: Word, right: Word, length: int) -> int:
    # Linearity over the binary field lets us evaluate just the difference.
    delta = left ^ right
    return sum(probe(delta, j) for j in range(natural(length)))


def main() -> None:
    # 12 = 2^2 * 3 and 48 = 2^4 * 3.
    a, b = {0: 2, 1: 1}, {0: 4, 1: 1}
    print("12 and 48")
    for name, parity in [("Presence", False), ("Parity", True)]:
        print(f"{name} collision: {local(a, parity=parity) == local(b, parity=parity)}")
    left, right = encode_counts(a), encode_counts(b)
    print("Input   Direct   Counts   Mixed")
    for n, word in [(12, left), (48, right)]:
        print(f"{n:>5}   {row(encode_integer(n), 6)}   {row(word, 6)}   {row(word, 8, mixed=True)}")
    for length in (8, 64, 1024):
        print(f"Mixed disagreements: {differences(left, right, length)}/{length}")


if __name__ == "__main__":
    main()
