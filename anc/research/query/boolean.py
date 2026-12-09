"""Boolean truth tables and exact deterministic query complexity."""

from functools import lru_cache
from itertools import permutations
from math import factorial


def mask(n):
    return (1 << (1 << n)) - 1


def restrict(table, n, bit, value):
    result = 0
    for x in range(1 << (n - 1)):
        low = x & ((1 << bit) - 1)
        high = x >> bit
        old = low | (value << bit) | (high << (bit + 1))
        result |= ((table >> old) & 1) << x
    return result


@lru_cache(maxsize=None)
def deterministic(table, n):
    if table == 0 or table == mask(n):
        return 0
    return 1 + min(
        max(deterministic(restrict(table, n, bit, 0), n - 1),
            deterministic(restrict(table, n, bit, 1), n - 1))
        for bit in range(n)
    )


def _permutation(n, kind, bit):
    count = 1 << n
    if kind == "flip":
        return tuple(x ^ (1 << bit) for x in range(count))
    return tuple((x & ~((1 << bit) | (1 << (bit + 1))))
                 | ((x & (1 << bit)) << 1)
                 | ((x & (1 << (bit + 1))) >> 1)
                 for x in range(count))


@lru_cache(maxsize=None)
def generators(n):
    return tuple(_permutation(n, "flip", bit) for bit in range(n)) + tuple(
        _permutation(n, "swap", bit) for bit in range(n - 1)
    )


def transform(table, permutation):
    result = 0
    while table:
        bit = table & -table
        result |= 1 << permutation[bit.bit_length() - 1]
        table -= bit
    return result


def orbit(table, n):
    full = mask(n)
    seen = {table, table ^ full}
    pending = [table, table ^ full]
    moves = generators(n)
    while pending:
        value = pending.pop()
        for permutation in moves:
            other = transform(value, permutation)
            if other not in seen:
                seen.add(other)
                pending.append(other)
    return seen


def classes(n, limit=None):
    """Yield least integer representatives of all NPN classes.

    The n=5 walk uses a 512 MiB visited bitmap. Its full run is expensive;
    limit permits a small timing sample without materializing all classes.
    """
    if not 1 <= n <= 5:
        raise ValueError("n must be between 1 and 5")
    count = 0
    if n <= 4:
        seen = set()
        for table in range(mask(n) + 1):
            if table in seen:
                continue
            seen.update(orbit(table, n))
            yield table
            count += 1
            if count == limit:
                return
    else:
        seen = bytearray(1 << 29)
        expected = class_count(n)
        for table in range(1 << 32):
            if seen[table >> 3] & (1 << (table & 7)):
                continue
            for member in orbit(table, n):
                seen[member >> 3] |= 1 << (member & 7)
            yield table
            count += 1
            if count == limit or count == expected:
                return


def class_count(n):
    """Count NPN orbits by Burnside's lemma without enumerating truth tables."""
    if not 1 <= n <= 5:
        raise ValueError("n must be between 1 and 5")
    total = 0
    for order in permutations(range(n)):
        for negations in range(1 << n):
            action = [sum(((((x >> order[bit]) & 1) ^
                            ((negations >> bit) & 1)) << bit) for bit in range(n))
                      for x in range(1 << n)]
            seen = set()
            cycles = 0
            even = True
            for start in range(1 << n):
                if start in seen:
                    continue
                x = start
                length = 0
                while x not in seen:
                    seen.add(x)
                    x = action[x]
                    length += 1
                cycles += 1
                even &= length % 2 == 0
            total += (1 + int(even)) * (1 << cycles)
    return total // (2 * (1 << n) * factorial(n))



def and_table(n):
    return 1 << ((1 << n) - 1)


def parity_table(n):
    return sum((x.bit_count() & 1) << x for x in range(1 << n))


@lru_cache(maxsize=None)
def and_restriction_bound(table, n):
    if table.bit_count() in (1, (1 << n) - 1):
        return n
    if n == 0:
        return 0
    return max(and_restriction_bound(restrict(table, n, bit, value), n - 1)
               for bit in range(n) for value in (0, 1))
