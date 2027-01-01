"""Integer operations on IEEE 754 binary32 words. Standard library only."""
from collections.abc import Iterable

SIGN = 1 << 31
MASK = (1 << 32) - 1


def check(word: int) -> None:
    if type(word) is not int or not 0 <= word <= MASK:
        raise ValueError("Expected an unsigned 32-bit Python integer")
    if word & 0x7F800000 == 0x7F800000:
        raise ValueError("Ranking and distance require finite scores")


def order_key(word: int) -> int:
    """Monotone numeric key. Raw words remain available for bit identity."""
    check(word)
    if word == SIGN:  # IEEE negative zero compares equal to positive zero.
        word = 0
    return word ^ (MASK if word & SIGN else SIGN)


def rank(words: Iterable[int]) -> list[int]:
    """Largest score first, then lowest index. Reject an empty score vector."""
    keys = [order_key(w) for w in words]
    if not keys:
        raise ValueError("Empty score vector")
    return sorted(range(len(keys)), key=keys.__getitem__, reverse=True)


def split_depth(higher: int, lower: int) -> int:
    """Shortest MSB prefix that separates two ordered keys. Inspect all for a tie."""
    return 33 - (higher ^ lower).bit_length() if higher != lower else 32


def depths(words: Iterable[int], k: int) -> tuple[int, int]:
    """Offline diagnostics for top-k membership and the complete strict ranking.

    Read all 32 bits on equal keys at a required boundary, then break ties by
    index. For singleton rows the full ranking is known without any bits.
    """
    keys = sorted((order_key(w) for w in words), reverse=True)
    if not 1 <= k <= len(keys):
        raise ValueError("k must be between 1 and the number of scores")
    gaps = [split_depth(a, b) for a, b in zip(keys, keys[1:])]
    return (gaps[k - 1] if k < len(keys) else 0, max(gaps, default=0))


def scaled(word: int) -> int:
    """Return the exact signed count of binary32 units of size 2**-149."""
    check(word)
    exponent = (word >> 23) & 255
    fraction = word & 0x7FFFFF
    magnitude = fraction if exponent == 0 else ((1 << 23) | fraction) << (exponent - 1)
    return -magnitude if word & SIGN else magnitude


def squared(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """Squared Euclidean numerator for two equal-length scaled vectors."""
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True))


def top_set(words: Iterable[int], k: int) -> tuple[set[int], int]:
    """Partition only the group straddling rank k. Return membership and depth."""
    keys = [order_key(w) for w in words]
    if not 1 <= k <= len(keys):
        raise ValueError("k must be between 1 and the number of scores")
    active = list(range(len(keys)))
    if k == len(keys):
        return set(active), 0
    chosen = set()
    for depth in range(1, 33):
        bit = 1 << (32 - depth)
        ones, zeros = [], []
        for i in active:
            (ones if keys[i] & bit else zeros).append(i)
        needed = k - len(chosen)
        if len(ones) == needed:
            return chosen.union(ones), depth
        if len(ones) > needed:
            active = ones
        else:
            chosen.update(ones)
            active = zeros
    # Stable partitions retain the original order within an exact tie.
    return chosen.union(active[:k - len(chosen)]), 32
