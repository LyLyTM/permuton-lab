import math
import random
import unittest
from fractions import Fraction

from permutonlab.core import (
    antidiagonal, birkhoff, block_diagonal, brute_force_distribution,
    collision, column_sequences, cond_entropy_band, deficit, diagonal,
    independent, max_prob, mixture, mutual_info, pattern_distribution,
    pattern_prob_fraction, random_birkhoff, renyi, restrict, shannon,
    subsample_distribution, support, two_by_two, validate,
)


class TestModel(unittest.TestCase):
    def test_families_validate(self):
        for M in [independent(2), diagonal(3), antidiagonal(4),
                  block_diagonal(4, 2), two_by_two(Fraction(1, 3)),
                  mixture(independent(3), diagonal(3), Fraction(1, 2))]:
            validate(M)

    def test_invalid_rejected(self):
        with self.assertRaises(ValueError):
            validate(((Fraction(1, 3), Fraction(1, 6)),
                      (Fraction(1, 6), Fraction(1, 6))))
        with self.assertRaises(ValueError):
            two_by_two(Fraction(2, 3))

    def test_column_sequences_probabilities_sum_to_one(self):
        for n, k in [(1, 2), (5, 3), (7, 2), (4, 4)]:
            self.assertEqual(
                sum(p for _s, _c, p in column_sequences(n, k)), 1)


class TestPatternLaw(unittest.TestCase):
    def test_matches_brute_force(self):
        cases = [(diagonal(2), 3), (diagonal(3), 4),
                 (two_by_two(Fraction(1, 3)), 4), (block_diagonal(4, 2), 3),
                 (antidiagonal(3), 4),
                 (mixture(independent(2), diagonal(2), Fraction(1, 3)), 4)]
        for M, n in cases:
            d = pattern_distribution(M, n, exact=True)
            b = brute_force_distribution(M, n)
            self.assertEqual(sum(d.values()), 1)
            for sigma in d:
                self.assertEqual(d[sigma], b.get(sigma, Fraction(0)))

    def test_matches_reference_fraction(self):
        rng = random.Random(7)
        M = random_birkhoff(3, rng)
        d = pattern_distribution(M, 4, exact=True)
        for sigma, p in d.items():
            self.assertEqual(p, pattern_prob_fraction(M, sigma))

    def test_float_matches_exact(self):
        M = mixture(independent(3), diagonal(3), Fraction(2, 5))
        de = pattern_distribution(M, 5, exact=True)
        df = pattern_distribution(M, 5, exact=False)
        for sigma in de:
            self.assertAlmostEqual(float(de[sigma]), df[sigma], places=12)

    def test_independent_is_uniform(self):
        for k in (2, 3):
            d = pattern_distribution(independent(k), 5, exact=True)
            self.assertTrue(all(p == Fraction(1, 120) for p in d.values()))
            self.assertAlmostEqual(shannon(d), math.log(120), places=12)
            self.assertAlmostEqual(deficit(d, 5), 0.0, places=12)

    def test_support_always_full_for_density_permutons(self):
        # All n points land in one positive cell with positive
        # probability, and inside a cell every pattern is possible:
        # H^0_n = log(n!) for every discrete permuton in this lab.
        for M in [diagonal(2), diagonal(3), antidiagonal(3),
                  block_diagonal(4, 2)]:
            d = pattern_distribution(M, 5, exact=True)
            self.assertEqual(support(d), 120)

    def test_diagonal_antidiagonal_same_entropy(self):
        for k in (2, 3):
            hd = shannon(pattern_distribution(diagonal(k), 5, exact=True))
            ha = shannon(pattern_distribution(antidiagonal(k), 5, exact=True))
            self.assertAlmostEqual(hd, ha, places=12)

    def test_two_by_two_symmetry_and_max_at_independence(self):
        hs = {}
        for a in [Fraction(i, 20) for i in range(0, 11)]:
            hs[a] = shannon(pattern_distribution(two_by_two(a), 5,
                                                 exact=True))
        for a in hs:
            self.assertAlmostEqual(hs[a], hs[Fraction(1, 2) - a], places=10)
        self.assertEqual(max(hs, key=hs.get), Fraction(1, 4))

    def test_marginal_consistency_random_subsample_only(self):
        M = mixture(independent(3), diagonal(3), Fraction(1, 2))
        d5 = pattern_distribution(M, 5, exact=True)
        for m in (2, 3):
            self.assertEqual(subsample_distribution(d5, 5, m),
                             pattern_distribution(M, m, exact=True))
        # Fixed X-rank positions are biased: TV distance is positive.
        sub = restrict(d5, (0, 1, 2))
        direct = pattern_distribution(M, 3, exact=True)
        tv = sum(abs(sub[s] - direct[s]) for s in direct) / 2
        self.assertEqual(tv, Fraction(1063, 17496))


class TestEntropyGrowth(unittest.TestCase):
    def test_renyi_nondecreasing_census(self):
        # The abstract's headline claim, checked exactly on a census
        # of rational permutons: H^alpha_n nondecreasing in n for
        # alpha in {0, 1, 2, inf}.  alpha=0 is equality log(n!) here.
        rng = random.Random(20261224)
        mats = [random_birkhoff(3, rng) for _ in range(12)]
        mats += [diagonal(3), antidiagonal(3), block_diagonal(4, 2),
                 two_by_two(Fraction(2, 5))]
        for M in mats:
            prev = None
            for n in range(1, 6):
                d = pattern_distribution(M, n, exact=True)
                cur = [renyi(d, a) for a in (0, 1, 2, float("inf"))]
                if prev is not None:
                    for before, after in zip(prev, cur):
                        self.assertGreaterEqual(after, before - 1e-12)
                prev = cur

    def test_max_prob_nonincreasing_collision_nonincreasing(self):
        M = diagonal(3)
        maxps, colls = [], []
        for n in range(1, 7):
            d = pattern_distribution(M, n, exact=True)
            maxps.append(max_prob(d))
            colls.append(collision(d))
        self.assertTrue(all(b <= a for a, b in zip(maxps, maxps[1:])))
        self.assertTrue(all(b <= a for a, b in zip(colls, colls[1:])))

    def test_deficit_per_point_approaches_mutual_info_from_below(self):
        # Observed in this lab (not claimed as a theorem): D_n / n
        # increases toward I(X;Y) of a single point.
        for M in [diagonal(2), diagonal(3),
                  mixture(independent(3), diagonal(3), Fraction(1, 2)),
                  two_by_two(Fraction(2, 5))]:
            info = mutual_info(M)
            ratios = []
            for n in range(2, 7):
                d = pattern_distribution(M, n, exact=True)
                ratios.append(deficit(d, n) / n)
            self.assertTrue(all(r < info for r in ratios))
            self.assertTrue(all(b > a for a, b in zip(ratios, ratios[1:])))

    def test_mutual_info_values(self):
        self.assertAlmostEqual(mutual_info(independent(3)), 0.0, places=12)
        self.assertAlmostEqual(mutual_info(diagonal(3)), math.log(3),
                               places=12)
        self.assertAlmostEqual(cond_entropy_band(diagonal(3)), 0.0,
                               places=12)
        self.assertAlmostEqual(cond_entropy_band(independent(3)),
                               math.log(3), places=12)

    def test_birkhoff_extremes_are_scaled_permutations(self):
        M = birkhoff([Fraction(1)], [(2, 0, 1)])
        validate(M)
        self.assertAlmostEqual(mutual_info(M), math.log(3), places=12)


if __name__ == "__main__":
    unittest.main()
