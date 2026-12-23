"""Benchmark tables for permuton-lab.  Run: python3 -m benchmarks.bench"""

import math
import random
import statistics
from fractions import Fraction

from permutonlab.core import (
    antidiagonal, block_diagonal, collision, cond_entropy_band, deficit,
    diagonal, independent, max_prob, mixture, mutual_info,
    pattern_distribution, random_birkhoff, renyi, restrict,
    shannon, subsample_distribution,
    support, two_by_two,
)

_cache = {}


def dist(M, n):
    key = (M, n)
    if key not in _cache:
        _cache[key] = pattern_distribution(M, n, exact=(n <= 7))
    return _cache[key]


FAMILIES = [
    ("independent k=2", independent(2), 8),
    ("diagonal k=2", diagonal(2), 8),
    ("antidiagonal k=2", antidiagonal(2), 8),
    ("diagonal k=3", diagonal(3), 7),
    ("independent k=3", independent(3), 7),
    ("block 4x4 (2x2 blocks)", block_diagonal(4, 2), 6),
    ("diagonal k=4", diagonal(4), 6),
    ("mix indep/diag k=3 eps=1/2",
     mixture(independent(3), diagonal(3), Fraction(1, 2)), 7),
    ("2x2 a=3/8", two_by_two(Fraction(3, 8)), 8),
]


def table1():
    print("== 1. Shannon growth by family (exact n<=7, float n=8) ==")
    for name, M, nmax in FAMILIES:
        row = []
        for n in range(2, nmax + 1):
            d = dist(M, n)
            row.append(f"n={n}: H={shannon(d):.3f} "
                       f"H/logn={shannon(d)/math.log(n):.2f} "
                       f"maxp={float(max_prob(d)):.4f}")
        print(f"{name:28s} I={mutual_info(M):.3f}  " + " | ".join(row))


def table2():
    print("\n== 2. Renyi monotonicity census (alpha = 0, 1, 2, inf) ==")
    rng = random.Random(20261224)
    mats = [random_birkhoff(3, rng) for _ in range(24)]
    mats += [M for _name, M, _n in FAMILIES[:5]]
    violations = 0
    min_increment = [math.inf] * 4
    for M in mats:
        prev = None
        for n in range(1, 7):
            d = dist(M, n)
            cur = [renyi(d, a) for a in (0, 1, 2, float("inf"))]
            if prev is not None:
                for i in range(4):
                    min_increment[i] = min(min_increment[i],
                                           cur[i] - prev[i])
                    if cur[i] < prev[i] - 1e-12:
                        violations += 1
            prev = cur
    print(f"{len(mats)} permutons, n=1..6: violations={violations}, "
          f"min increments alpha=0,1,2,inf: "
          + ", ".join(f"{x:.4f}" for x in min_increment))
    for name, M, _n in FAMILIES[:4]:
        d = dist(M, 6)
        print(f"  spectrum n=6 {name:20s} " + " ".join(
            f"H^{a}={renyi(d, a):.3f}" for a in (0, 1, 2, float("inf"))))


def table3():
    print("\n== 3. Deficit D_n = log(n!) - H_n, per point, vs I(X;Y) ==")
    for name, M, nmax in FAMILIES:
        ratios = [deficit(dist(M, n), n) / n for n in range(2, nmax + 1)]
        print(f"{name:28s} I={mutual_info(M):.4f} D_n/n: "
              + " ".join(f"{r:.4f}" for r in ratios))


def table4():
    print("\n== 4. k=2 family [[a,1/2-a],[1/2-a,a]], n=6 ==")
    for i in range(11):
        a = Fraction(i, 20)
        M = two_by_two(a)
        d = dist(M, 6)
        print(f"a={float(a):.2f} H={shannon(d):.4f} "
              f"D/n={deficit(d, 6)/6:.4f} I={mutual_info(M):.4f} "
              f"maxp={float(max_prob(d)):.4f} "
              f"collision={float(collision(d)):.5f}")


def table5():
    print("\n== 5. Mixture (1-eps)*independent + eps*diagonal, k=3, n=6 ==")
    for i in range(6):
        eps = Fraction(i, 5)
        M = mixture(independent(3), diagonal(3), eps)
        d = dist(M, 6)
        print(f"eps={float(eps):.1f} H={shannon(d):.4f} "
              f"D/n={deficit(d, 6)/6:.4f} I={mutual_info(M):.4f} "
              f"H(row|col)={cond_entropy_band(M):.4f}")


def table6():
    print("\n== 6. Entropy increments H_(n+1)-H_n vs log(n+1) ==")
    for name, M, nmax in FAMILIES[:4] + FAMILIES[7:8]:
        Hs = [shannon(dist(M, n)) for n in range(1, nmax + 1)]
        inc = [b - a for a, b in zip(Hs, Hs[1:])]
        print(f"{name:28s} increments: "
              + " ".join(f"{x:.3f}" for x in inc)
              + "  (log(n+1): "
              + " ".join(f"{math.log(n+1):.3f}"
                         for n in range(1, nmax)) + ")")


def table7():
    print("\n== 7. Census: 40 random rational permutons k=3, n=6 ==")
    rng = random.Random(20261224)
    infos, hs, ratios = [], [], []
    for _ in range(40):
        M = random_birkhoff(3, rng)
        d = dist(M, 6)
        info = mutual_info(M)
        infos.append(info)
        hs.append(shannon(d))
        if info > 1e-9:
            ratios.append((deficit(d, 6) / 6) / info)
    mi, mh = statistics.mean(infos), statistics.mean(hs)
    corr = (sum((a - mi) * (b - mh) for a, b in zip(infos, hs))
            / math.sqrt(sum((a - mi) ** 2 for a in infos)
                        * sum((b - mh) ** 2 for b in hs)))
    print(f"I in [{min(infos):.4f}, {max(infos):.4f}], "
          f"H_6 in [{min(hs):.4f}, {max(hs):.4f}] "
          f"(uniform would be {math.log(720):.4f}), corr(I,H_6)={corr:.3f}")
    print(f"(D_6/6)/I in [{min(ratios):.3f}, {max(ratios):.3f}], "
          f"mean {statistics.mean(ratios):.3f}")


def table8():
    print("\n== 8. Exact identities: support, marginals, coarse-graining ==")
    for name, M, _n in FAMILIES:
        d = dist(M, 5)
        print(f"{name:28s} support n=5: {support(d)}/120")
    M = mixture(independent(3), diagonal(3), Fraction(1, 2))
    ok = all(subsample_distribution(dist(M, 5), 5, m) == dist(M, m)
             for m in (2, 3))
    print(f"marginal consistency, random subsample n=5 -> m=3,2: {ok}")
    for keep in [(0, 1, 2), (0, 2, 4), (1, 3)]:
        sub = restrict(dist(M, 5), keep)
        direct = dist(M, len(keep))
        tv = sum(abs(sub[s] - direct[s]) for s in direct) / 2
        print(f"fixed X-positions {keep}: TV vs fresh sample = "
              f"{tv} = {float(tv):.4f}, H {shannon(sub):.4f} vs "
              f"{shannon(direct):.4f}")
    print("block 4x4 law == diagonal k=2 law at n=6: "
          f"{dist(block_diagonal(4, 2), 6) == dist(diagonal(2), 6)}")
    print("independent k=2 law == independent k=3 law at n=6: "
          f"{dist(independent(2), 6) == dist(independent(3), 6)}")
    print("diagonal vs antidiagonal k=3 entropy n=6: "
          f"{shannon(dist(diagonal(3), 6)):.6f} vs "
          f"{shannon(dist(antidiagonal(3), 6)):.6f}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
