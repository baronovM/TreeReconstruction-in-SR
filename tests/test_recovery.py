import unittest

import numpy as np

from symreg.experiment import Experiment, noisy
from symreg.exact import rooted_pcst
from symreg.models import MODELS
from symreg.recovery import METHODS, restore
from symreg.trees import Grammar, Node, log_likelihood


def equations():
    for name in MODELS:
        for extra in (False, True):
            for eq in Experiment(name, extra).eqs:
                yield f'{name} extra={extra} {eq.target}', eq


class TestRestore(unittest.TestCase):
    def test_ilp_matches_exhaustive_search_with_optional_functions(self):
        G = Grammar([Node('a', 'sq', 1), Node('b', 'sq', 1)], ['x'])
        P = np.array([[0.7, 0.1, 0.9], [0, 0.99, 0.6], [0.98, 0, 0.2]])
        matrices = [G.to_matrix(G.parse(f)) for f in ('x', 'a(x)', 'b(x)', 'a(b(x))', 'b(a(x))')]
        A = restore('ilp', P, G.ins, G.types)
        expected = max(matrices, key=lambda M: log_likelihood(M, P))
        np.testing.assert_array_equal(A, expected)

    def test_ilp_respects_typed_arity_and_recovers_noiseless_matrices(self):
        rng = np.random.default_rng(42)
        for tag, eq in equations():
            with self.subTest(eq=tag):
                np.testing.assert_array_equal(restore('ilp', eq.M, eq.G.ins, eq.G.types), eq.M)
                P = noisy(eq.M, rng.uniform(-1, 1, eq.M.shape), 1.0)
                A = restore('ilp', P, eq.G.ins, eq.G.types)
                np.testing.assert_array_equal(eq.G.to_matrix(eq.G.from_matrix(A)), A)
                self.assertGreaterEqual(log_likelihood(A, P) + 1e-8, log_likelihood(eq.M, P))

    def test_exact_pcst_connects_prizes_to_root(self):
        P = np.array([[0., 0.9, 0.1, 0.1], [0., 0., 0.95, 0.1],
                      [0., 0.95, 0., 0.1], [0., 0.1, 0.1, 0.]])
        self.assertEqual(set(map(tuple, rooted_pcst(P, 4, 0.5, 1e-4))), {(0, 1), (1, 2)})

    def test_noiseless_is_exact(self):
        for tag, eq in equations():
            for method in METHODS:
                with self.subTest(eq=tag, method=method):
                    self.assertTrue(np.array_equal(restore(method, eq.M.astype(float), eq.G.ins, eq.G.types), eq.M))

    def test_small_noise_is_exact(self):
        rng = np.random.default_rng(0)
        for tag, eq in equations():
            P = noisy(eq.M, rng.uniform(-1, 1, eq.M.shape), 0.3)
            for method in ('dfs', 'bfs', 'prim'):
                with self.subTest(eq=tag, method=method):
                    self.assertTrue(np.array_equal(restore(method, P, eq.G.ins, eq.G.types), eq.M))

    def test_output_is_typed_adjacency(self):
        # The 0/1 matrix has the same shape, and each edge targets a column whose type matches a slot in its row.
        rng = np.random.default_rng(1)
        for tag, eq in equations():
            P = noisy(eq.M, rng.uniform(-1, 1, eq.M.shape), 1.0)
            for method in METHODS:
                A = restore(method, P, eq.G.ins, eq.G.types)
                with self.subTest(eq=tag, method=method):
                    self.assertEqual(A.shape, P.shape)
                    self.assertTrue(set(np.unique(A)) <= {0, 1})
                    for i, j in np.argwhere(A):
                        self.assertIn(eq.G.types[j], eq.G.ins[i])

    def test_unknown_method(self):
        eq = next(equations())[1]
        with self.assertRaises(ValueError):
            restore('nope', eq.M, eq.G.ins, eq.G.types)

    def test_fallback_picks_distinct_variables(self):
        G = Grammar([Node('mul', 'mul', 2)], ['x', 'y', 'z'])
        for best in (2e-5, 0.8):
            P = np.array([[1., 0, 0, 0], [0, 0, best, 1e-5]])
            for method in METHODS:
                if method.endswith('prim'):
                    continue
                with self.subTest(method=method, best=best):
                    A = restore(method, P, G.ins, G.types)
                    self.assertEqual(str(G.from_matrix(A)), 'mul(y, z)')

    def test_fallback_can_reuse_variable_for_another_parent(self):
        G = Grammar([Node('mul', 'mul', 2), Node('sq', 'sq', 1)], ['x'])
        P = np.array([[1., 0, 0], [0, 1, 0], [0, 0, 0]])
        for method in ('dfs', 'bfs'):
            with self.subTest(method=method):
                A = restore(method, P, G.ins, G.types)
                self.assertEqual(str(G.from_matrix(A)), 'mul(sq(x), x)')

    def test_fallback_leaves_slot_empty_when_no_leaf_is_available(self):
        G = Grammar([Node('mul', 'mul', 2)], ['x'])
        P = np.array([[1., 0], [0, 0]])
        for method in ('dfs', 'bfs'):
            with self.subTest(method=method):
                A = restore(method, P, G.ins, G.types)
                np.testing.assert_array_equal(A, [[1, 0], [0, 1]])
                with self.assertRaises(ValueError):
                    G.from_matrix(A)


if __name__ == '__main__':
    unittest.main()
