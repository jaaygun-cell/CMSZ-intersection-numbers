"""Exact CMSZ intersection numbers, using only Python 3.9+ standard libraries.

Chen, Möller, Sauvaget and Zagier, Invent. Math. 222 (2020), 283–373.
https://doi.org/10.1007/s00222-020-00969-4
Equation numbers below refer to the published version.
"""
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import factorial, prod


def multiply(left, right, degree):
    """Polynomial product through the specified degree, constant term first."""
    result = [0] * (degree + 1)
    for i, x in enumerate(left):
        for j, y in enumerate(right):
            if i + j <= degree:
                result[i + j] += x * y
    return result


def power(poly, exponent, degree):
    result = [1]
    for _ in range(exponent):
        result = multiply(result, poly, degree)
    return result


# Index g records the coefficient of t^(2g) in B(t), t*A(t)
# and the series for d, respectively. See (14)–(16) and (102).
B, C, D = [1], [1], [0]


def minimal(g):
    """Return a(2g-2), d(2g-2), extending the series as needed."""
    for r in range(len(B), g + 1):
        B.append(-sum(Q(B[r-j], 4**j * factorial(2*j+1))
                      for j in range(1, r+1)))
        C.append((B[r] * factorial(2*r) - power(C, 2*r, r)[r]) / (2*r))
        D.append(Q(B[r-1] * factorial(2*r-1), 2)
                 - multiply(D, power(C, 2*r-1, r), r)[r])
    return C[g] / (2*g-1)**2, D[g] / (2*g-1)**2


@cache
def compositions(g, k):
    """Ordered decompositions of g into k positive integers."""
    if k == 1:
        return [(g,)] if g > 0 else []
    return [(i,) + rest for i in range(1, g-k+2)
            for rest in compositions(g-i, k-1)]


@cache
def ad(mu):
    """Return (a(mu), d(mu)) for a nonempty tuple of nonnegative orders."""
    if not mu or any(type(m) is not int or m < 0 for m in mu) or sum(mu) % 2:
        raise ValueError("Use a nonempty tuple of nonnegative orders with even sum.")
    g = sum(mu) // 2 + 1
    if len(mu) == 1:
        return minimal(g)

    u, v, *tail = mu
    a = d = Q(0)
    for k in range(1, min(u+1, v+1, g) + 1):
        # Assign labelled entries separately even when their orders coincide.
        for assignment in product(range(k), repeat=len(tail)):
            blocks = [tuple(m for m, j in zip(tail, assignment) if j == i)
                      for i in range(k)]
            for genera in compositions(g, k):
                poles = [2*r - 1 - sum(block)
                         for r, block in zip(genera, blocks)]
                if min(poles) <= 0:
                    continue
                assert sum(poles) + k == u + v + 2

                # Hurwitz factor divided by k!, via coefficient extraction.
                poly = [1]
                for p in poles:
                    poly = multiply(poly, [0] + [1]*p, u+1)
                coefficient = Q(poly[u+1], k)
                if not coefficient:
                    continue

                children = [ad(tuple(sorted((p-1,) + block)))
                            for p, block in zip(poles, blocks)]
                # Theorem 3.1, Eq. (17).
                term = coefficient * prod(
                    p * (2*r - 1 + len(block)) * ai
                    for p, r, block, (ai, di)
                    in zip(poles, genera, blocks, children)
                )
                a += term
                # Proposition 10.1, Eq. (103), symmetrized over all k
                # choices of distinguished block in the ordered sum.
                d += term * sum(di / ai for ai, di in children)

    denominator = (u+1) * (v+1)
    return a / denominator, d / denominator


if __name__ == "__main__":
    mu = (4, 4, 4, 1, 1, 1, 1)
    a, d = ad(mu)
    assert (a, d) == ad(mu[::-1])
    print("mu =", mu)
    print("a(mu) =", a)
    print("d(mu) =", d)
    print("pi^2 * c_area =", -d / (4*a))
