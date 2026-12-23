"""Exact toy census of permuton sampling entropy.

Model (defined by this lab, inspired only by the abstract of
arXiv:2612.37519): a discrete permuton is a k x k mass matrix M with
every row and column summing to 1/k.  A point is drawn by picking cell
(row i, column j) with probability M[i][j], then placing it uniformly
in that cell: X = (j + U)/k, Y = (i + V)/k with U, V independent
uniform.  Both marginals are uniform on [0, 1], so this is a genuine
permuton (with a piecewise-constant density).

The sampling pattern of n points sorts them by X and records the
ranks of their Y coordinates: a permutation sigma of 0..n-1 where
sigma[t] is the Y-rank of the t-th point in X order.

Exact pattern probabilities.  Sort by X first: the column sequence
c_0 <= c_1 <= ... <= c_{n-1} of the X-sorted points has probability
n! * prod_j (1/k)^{m_j} / m_j!  (m_j = number of points in column j;
the sorted X's are uniform on the simplex).  Given the columns, the
Y coordinates are independent, point t falling in row band i with
probability k*M[i][c_t] and uniform inside the band.  So the Y-order
s_1, ..., s_n (point indices by increasing Y) has probability given by
cutting the sequence s into k contiguous segments, segment i being
the points in band i, with weight prod over segments of
(prod_{t in segment} k*M[i][c_t]) / |segment|!  (uniform order inside
a band).  Summing over column sequences and cuts gives p(sigma)
exactly; with M scaled to integers the whole sum is integer
arithmetic, converted back to a Fraction at the end.
"""

from fractions import Fraction
from itertools import combinations, permutations, product
from math import factorial, log
import random


# ---------------------------------------------------------------- model

def validate(M):
    """Return k if M is a discrete permuton mass matrix, else raise."""
    k = len(M)
    if k == 0 or any(len(row) != k for row in M):
        raise ValueError("M must be a non-empty square matrix")
    target = Fraction(1, k)
    for i in range(k):
        if sum(M[i]) != target:
            raise ValueError(f"row {i} sums to {sum(M[i])}, not {target}")
        if sum(M[r][i] for r in range(k)) != target:
            raise ValueError(f"column {i} does not sum to {target}")
        if any(x < 0 for x in M[i]):
            raise ValueError("negative mass")
    return k


def independent(k):
    return tuple(tuple(Fraction(1, k * k) for _ in range(k))
                 for _ in range(k))


def diagonal(k):
    return tuple(tuple(Fraction(1, k) if i == j else Fraction(0)
                       for j in range(k)) for i in range(k))


def antidiagonal(k):
    return tuple(tuple(Fraction(1, k) if i + j == k - 1 else Fraction(0)
                       for j in range(k)) for i in range(k))


def block_diagonal(k, block):
    """Uniform mass inside diagonal blocks of the given size."""
    if k % block:
        raise ValueError("block must divide k")
    cell = Fraction(1, k * block)
    return tuple(tuple(cell if i // block == j // block else Fraction(0)
                       for j in range(k)) for i in range(k))


def two_by_two(a):
    """k=2 family [[a, 1/2-a], [1/2-a, a]]; a=1/4 is independence."""
    a = Fraction(a)
    if not 0 <= a <= Fraction(1, 2):
        raise ValueError("a must lie in [0, 1/2]")
    b = Fraction(1, 2) - a
    return ((a, b), (b, a))


def mixture(M, N, eps):
    """(1-eps)*M + eps*N."""
    eps = Fraction(eps)
    k = validate(M)
    if validate(N) != k:
        raise ValueError("size mismatch")
    return tuple(tuple((1 - eps) * M[i][j] + eps * N[i][j]
                       for j in range(k)) for i in range(k))


def birkhoff(weights, perms):
    """Convex combination of permutation matrices, scaled by 1/k.

    weights are Fractions summing to 1; perms[p][i] is the column of
    the 1 in row i.  Every such matrix is a discrete permuton, and
    every discrete permuton arises this way.
    """
    k = len(perms[0])
    if sum(weights) != 1:
        raise ValueError("weights must sum to 1")
    M = [[Fraction(0)] * k for _ in range(k)]
    for w, p in zip(weights, perms):
        for i in range(k):
            M[i][p[i]] += w / k
    M = tuple(tuple(row) for row in M)
    validate(M)
    return M


def random_birkhoff(k, rng, denom=12):
    """Random rational permuton: random convex combo of all k! perms."""
    perms = list(permutations(range(k)))
    cuts = sorted(rng.randrange(denom + 1) for _ in range(len(perms) - 1))
    parts, prev = [], 0
    for c in cuts + [denom]:
        parts.append(c - prev)
        prev = c
    weights = [Fraction(p, denom) for p in parts]
    return birkhoff(weights, perms)


# ------------------------------------------------------- pattern law

def column_sequences(n, k):
    """Nondecreasing column sequences with their exact probabilities."""
    out = []
    for bars in combinations(range(n + k - 1), k - 1):
        counts, prev = [], -1
        for b in list(bars) + [n + k - 1]:
            counts.append(b - prev - 1)
            prev = b
        seq = tuple(j for j, m in enumerate(counts) for _ in range(m))
        prob = Fraction(factorial(n), k ** n)
        for m in counts:
            prob /= factorial(m)
        out.append((seq, counts, prob))
    return out


def _cuts(n, k):
    """Ways to cut a length-n sequence into k contiguous segments,
    as tuples of segment lengths."""
    if k == 1:
        yield (n,)
        return
    for bars in combinations(range(n + k - 1), k - 1):
        lens, prev = [], -1
        for b in list(bars) + [n + k - 1]:
            lens.append(b - prev - 1)
            prev = b
        yield tuple(lens)


def pattern_prob_fraction(M, sigma):
    """Reference implementation: p(sigma) as an exact Fraction."""
    k = validate(M)
    n = len(sigma)
    s = sorted(range(n), key=lambda t: sigma[t])  # Y order
    total = Fraction(0)
    for seq, _counts, pc in column_sequences(n, k):
        q = [[k * M[i][seq[t]] for i in range(k)] for t in range(n)]
        sub = Fraction(0)
        for lens in _cuts(n, k):
            term, pos = Fraction(1), 0
            for i, length in enumerate(lens):
                for r in range(pos, pos + length):
                    term *= q[s[r]][i]
                term /= factorial(length)
                pos += length
            sub += term
        total += pc * sub
    return total


def pattern_distribution(M, n, exact=True):
    """Full distribution {sigma: p(sigma)} over all n! patterns.

    exact=True uses integer arithmetic (M scaled by a common
    denominator) and returns Fractions; exact=False returns floats
    and is the route for n=8.
    """
    k = validate(M)
    sigmas = list(permutations(range(n)))
    orders = [sorted(range(n), key=lambda t, sg=sg: sg[t]) for sg in sigmas]
    cuts = list(_cuts(n, k))
    cut_weight = [tuple(1.0 / factorial(length) for length in lens)
                  for lens in cuts]
    if exact:
        from math import gcd
        denom = 1
        for row in M:
            for x in row:
                denom = denom * x.denominator // gcd(denom, x.denominator)
        mint = [[int(M[i][j] * denom) for j in range(k)] for i in range(k)]
        # p(sigma) = n! / denom^n * sum_c [1/prod m_j!] *
        #            sum_cuts prod_i [prod m / |seg_i|!]
        # Multiply through by (n!)^(2k) to stay in integers.
        big = factorial(n) ** (2 * k)
        acc = [0] * len(sigmas)
        for seq, counts, _pc in column_sequences(n, k):
            wcol = big
            for m in counts:
                wcol //= factorial(m)
            # qint[t][i] = mint[i][seq[t]]
            for idx, s in enumerate(orders):
                # prefix products per band along Y order
                pref, zcnt = [], []
                for i in range(k):
                    row, zrow = [1] * (n + 1), [0] * (n + 1)
                    for r in range(n):
                        v = mint[i][seq[s[r]]]
                        row[r + 1] = row[r] * (v if v else 1)
                        zrow[r + 1] = zrow[r] + (0 if v else 1)
                    pref.append(row)
                    zcnt.append(zrow)
                sub = 0
                for lens in cuts:
                    term, pos = 1, 0
                    for i, length in enumerate(lens):
                        if length:
                            if zcnt[i][pos + length] > zcnt[i][pos]:
                                term = 0
                                break
                            term *= pref[i][pos + length] // pref[i][pos]
                        pos += length
                    if term:
                        w = big
                        for length in lens:
                            w //= factorial(length)
                        sub += term * w
                acc[idx] += wcol * sub
        scale = Fraction(factorial(n), denom ** n * big * big)
        return {sg: acc[i] * scale for i, sg in enumerate(sigmas)}
    acc = [0.0] * len(sigmas)
    mf = [[float(M[i][j]) for j in range(k)] for i in range(k)]
    for seq, _counts, pc in column_sequences(n, k):
        pcf = float(pc)
        for idx, s in enumerate(orders):
            pref, zcnt = [], []
            for i in range(k):
                row, zrow = [1.0] * (n + 1), [0] * (n + 1)
                for r in range(n):
                    v = k * mf[i][seq[s[r]]]
                    row[r + 1] = row[r] * (v if v else 1.0)
                    zrow[r + 1] = zrow[r] + (0 if v else 1)
                pref.append(row)
                zcnt.append(zrow)
            sub = 0.0
            for lens, cw in zip(cuts, cut_weight):
                term, pos = 1.0, 0
                for i, length in enumerate(lens):
                    if length:
                        if zcnt[i][pos + length] > zcnt[i][pos]:
                            term = 0.0
                            break
                        term *= pref[i][pos + length] / pref[i][pos]
                    term *= cw[i]
                    pos += length
                sub += term
            acc[idx] += pcf * sub
    return {sg: acc[i] for i, sg in enumerate(sigmas)}


def brute_force_distribution(M, n):
    """Independent reference for tiny n, k: enumerate labelled points'
    cells and their X/Y total orders directly from the definition."""
    k = validate(M)
    cells = [(i, j) for i in range(k) for j in range(k)]
    dist = {}
    for assign in product(cells, repeat=n):
        p_assign = Fraction(1)
        for (i, j) in assign:
            p_assign *= M[i][j]
        if not p_assign:
            continue
        cols = [c[1] for c in assign]
        rows = [c[0] for c in assign]
        for pi in permutations(range(n)):  # X order of labelled points
            if any(cols[pi[t]] > cols[pi[t + 1]] for t in range(n - 1)):
                continue
            px = Fraction(1)
            for j in range(k):
                px /= factorial(cols.count(j))
            for tau in permutations(range(n)):  # Y order
                if any(rows[tau[t]] > rows[tau[t + 1]]
                       for t in range(n - 1)):
                    continue
                py = Fraction(1)
                for i in range(k):
                    py /= factorial(rows.count(i))
                # sigma[t] = Y-rank of t-th point in X order
                yrank = [0] * n
                for r, pt in enumerate(tau):
                    yrank[pt] = r
                sigma = tuple(yrank[pi[t]] for t in range(n))
                dist[sigma] = dist.get(sigma, Fraction(0)) \
                    + p_assign * px * py
    return dist


# ------------------------------------------------------------ metrics

def support(dist):
    return sum(1 for p in dist.values() if p > 0)


def max_prob(dist):
    return max(dist.values())


def collision(dist):
    """sum p^2, exact when dist is exact."""
    return sum(p * p for p in dist.values())


def shannon(dist):
    return -sum(float(p) * log(float(p)) for p in dist.values() if p > 0)


def renyi(dist, alpha):
    """Rényi entropy of order alpha in {0, 1, 2, inf}, natural log."""
    if alpha == 0:
        return log(support(dist))
    if alpha == 1:
        return shannon(dist)
    if alpha == 2:
        return -log(float(collision(dist)))
    if alpha == float("inf"):
        return -log(float(max_prob(dist)))
    raise ValueError("alpha must be 0, 1, 2 or inf")


def deficit(dist, n):
    """log(n!) - H_n: entropy lost against the uniform pattern law."""
    return log(factorial(n)) - shannon(dist)


def mutual_info(M):
    """I(X;Y) for one point, natural log: sum M log(k^2 M)."""
    k = validate(M)
    return sum(float(M[i][j]) * log(k * k * float(M[i][j]))
               for i in range(k) for j in range(k) if M[i][j] > 0)


def cond_entropy_band(M):
    """H(row band | column band) for one point, natural log."""
    k = validate(M)
    total = 0.0
    for j in range(k):
        for i in range(k):
            p = float(k * M[i][j])  # P(row i | column j)
            if p > 0:
                total -= (1.0 / k) * p * log(p)
    return total


def restrict(dist, keep):
    """Pattern law of the points at fixed X-rank positions `keep`.

    Warning: this is NOT the pattern law at sample size len(keep) --
    selecting by X-rank biases the sub-sample (the three smallest-X
    points are not three fresh points).  Marginal consistency holds
    for a uniformly random subset of positions, see
    subsample_distribution.
    """
    out = {}
    for sigma, p in dist.items():
        sub = [sigma[t] for t in keep]
        rank = {v: r for r, v in enumerate(sorted(sub))}
        key = tuple(rank[v] for v in sub)
        out[key] = out.get(key, 0) + p
    return out


def subsample_distribution(dist, n, m):
    """Pattern law of a uniformly random m-subset of the n points:
    the average of restrict() over all position subsets.  This one
    does equal the pattern law of the same permuton at size m."""
    keeps = list(combinations(range(n), m))
    out = {}
    for keep in keeps:
        for key, p in restrict(dist, keep).items():
            out[key] = out.get(key, 0) + p / len(keeps)
    return out
