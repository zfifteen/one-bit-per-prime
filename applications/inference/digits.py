"""Exact bit-serial nearest-prototype classification. Python 3.10+."""
from collections import Counter
from collections.abc import Iterator
from random import Random

# a, b, c, d, e, f, g = top, upper right, lower right, bottom,
# lower left, upper left, center. Bit zero corresponds to segment a.
DIGITS = (0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F)
WIDTH = 8
LEVEL = (1 << WIDTH) - 1
Reading = tuple[int, ...]


def planes(reading: Reading, width: int) -> Iterator[int]:
    """Yield packed planes lazily, most significant first."""
    if width < 1 or not reading or any(
        type(v) is not int or not 0 <= v < 1 << width for v in reading
    ):
        raise ValueError("Expected a nonempty unsigned reading of the given width")
    for k in reversed(range(width)):
        yield sum(((v >> k) & 1) << j for j, v in enumerate(reading))


def certified(costs: list[int], masks: tuple[int, ...], remaining: int) -> int | None:
    """Return the winner if every suffix agrees, else None. First index wins ties."""
    best = min(range(len(costs)), key=costs.__getitem__)
    for rival, cost in enumerate(costs):
        if rival == best:
            continue
        swing = (masks[best] ^ masks[rival]).bit_count() * remaining
        # A rival with a smaller index wins even an exact tie.
        if cost - costs[best] < swing + int(rival < best):
            return None
    return best


def classify(stream: Iterator[int], masks: tuple[int, ...], width: int,
             *, early: bool = True) -> tuple[int, int]:
    """Consume up to width valid planes. Return (prototype index, planes read).

    All prototype masks and planes must use the same feature positions.
    At least one mask and a positive width are required.
    """
    if width < 1 or not masks or any(type(m) is not int or m < 0 for m in masks):
        raise ValueError("Expected unsigned masks and positive width")
    costs = [0] * len(masks)
    for used in range(width + 1):
        left = width - used
        if not left:
            return min(range(len(costs)), key=costs.__getitem__), used
        if early:
            winner = certified(costs, masks, (1 << left) - 1)
            if winner is not None:
                return winner, used
        plane = next(stream, None)
        if type(plane) is not int or plane < 0:
            raise ValueError("Missing or invalid bit plane")
        for i, mask in enumerate(masks):
            costs[i] += (plane ^ mask).bit_count() << (left - 1)
    raise AssertionError("unreachable")


def reference(reading: Reading, masks: tuple[int, ...], width: int) -> int:
    """Independent squared Euclidean distance to each endpoint prototype."""
    level = (1 << width) - 1
    return min(range(len(masks)), key=lambda i: sum(
        (x - (level if (masks[i] >> j) & 1 else 0)) ** 2
        for j, x in enumerate(reading)
    ))


def samples() -> Iterator[tuple[str, Reading]]:
    rng = Random(20270101)
    for mask in DIGITS:
        for _ in range(1000):
            yield "near", tuple(
                LEVEL - rng.randrange(64) if mask >> j & 1 else rng.randrange(64)
                for j in range(7)
            )
    for _ in range(10000):
        yield "uniform", tuple(rng.randrange(256) for j in range(7))
    # Digits 1 and 4 differ only at f and g. The sum 255 gives an exact tie.
    for f in range(256):
        yield "boundary", (0, 255, 255, 0, 0, f, LEVEL - f)


def experiment() -> None:
    hist = {name: Counter() for name in ("near", "uniform", "boundary")}
    for name, x in samples():
        expected = reference(x, DIGITS, WIDTH)
        full, _ = classify(planes(x, WIDTH), DIGITS, WIDTH, early=False)
        fast, used = classify(planes(x, WIDTH), DIGITS, WIDTH)
        if fast != expected or full != expected:
            raise AssertionError((name, x, expected, full, fast))
        hist[name][used] += 1
    print("group      cases  mismatches  planes read/full  histogram (planes:cases)")
    for name, counts in hist.items():
        n = sum(counts.values())
        reads = sum(k * count for k, count in counts.items())
        bins = " ".join(f"{k}:{counts[k]}" for k in sorted(counts))
        print(f"{name:10} {n:5}           0  {reads:5}/{WIDTH*n:<8}  {bins}")


if __name__ == "__main__":
    experiment()
