"""Exact arithmetic in Q(sqrt(2)): elements a + b*sqrt(2) with Fraction coefficients."""

from fractions import Fraction
from math import isqrt


def _rational_sqrt(q):
    """Square root of a nonnegative Fraction when it is a rational square, else None."""
    if q < 0:
        return None
    n, d = isqrt(q.numerator), isqrt(q.denominator)
    if n * n == q.numerator and d * d == q.denominator:
        return Fraction(n, d)
    return None


class Q2:
    __slots__ = ("a", "b")

    def __init__(self, a=0, b=0):
        self.a = Fraction(a)
        self.b = Fraction(b)

    def __add__(self, o):
        o = _lift(o)
        return Q2(self.a + o.a, self.b + o.b)

    __radd__ = __add__

    def __neg__(self):
        return Q2(-self.a, -self.b)

    def __sub__(self, o):
        return self + (-_lift(o))

    def __rsub__(self, o):
        return _lift(o) - self

    def __mul__(self, o):
        o = _lift(o)
        return Q2(self.a * o.a + 2 * self.b * o.b, self.a * o.b + self.b * o.a)

    __rmul__ = __mul__

    def inv(self):
        n = self.a * self.a - 2 * self.b * self.b
        if n == 0:
            raise ZeroDivisionError
        return Q2(self.a / n, -self.b / n)

    def __truediv__(self, o):
        return self * _lift(o).inv()

    def __rtruediv__(self, o):
        return _lift(o) * self.inv()

    def __eq__(self, o):
        o = _lift(o)
        return self.a == o.a and self.b == o.b

    def __hash__(self):
        return hash((self.a, self.b))

    def __bool__(self):
        return bool(self.a or self.b)

    def sqrt(self):
        """A square root in Q(sqrt 2) when one exists, else None."""
        if self.b == 0:
            r = _rational_sqrt(self.a)
            if r is not None:
                return Q2(r)
            r = _rational_sqrt(self.a / 2)
            return None if r is None else Q2(0, r)
        n = _rational_sqrt(self.a * self.a - 2 * self.b * self.b)
        if n is None:
            return None
        for s in (n, -n):
            c2 = _rational_sqrt((self.a + s) / 2)
            if c2 is None or c2 == 0:
                continue
            return Q2(c2, self.b / (2 * c2))
        return None

    def __repr__(self):
        return fmt(self)


def _lift(x):
    return x if isinstance(x, Q2) else Q2(x)


ZERO = Q2(0)
ONE = Q2(1)


def fmt(z):
    """Canonical text: `a`, `b*r2` or `a+b*r2` with reduced fractions."""
    a, b = z.a, z.b
    if b == 0:
        return str(a)
    bt = "r2" if b == 1 else "-r2" if b == -1 else f"{b}*r2"
    if a == 0:
        return bt
    return f"{a}+{bt}" if not bt.startswith("-") else f"{a}{bt}"


def parse(text):
    """Inverse of `fmt`."""
    t = text.replace(" ", "")
    if "r2" not in t:
        return Q2(Fraction(t))
    head, _, _ = t.partition("r2")
    cut = max(head.rfind("+"), head.rfind("-"))
    if cut > 0:
        a, bs = Fraction(head[:cut]), head[cut:]
    else:
        a, bs = Fraction(0), head
    bs = bs.rstrip("*")
    b = Fraction(1) if bs in ("", "+") else Fraction(-1) if bs == "-" else Fraction(bs)
    return Q2(a, b)
