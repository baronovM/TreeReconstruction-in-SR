import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from symreg.experiment import Experiment, load, logit_normal, noisy
from symreg.models import Fields
from symreg.trees import Field


class TestNoise(unittest.TestCase):
    def test_noisy(self):
        M = Experiment('vdp').eqs[0].M
        U = np.random.default_rng(0).uniform(-1, 1, M.shape)
        np.testing.assert_array_equal(noisy(M, U, 0), M)
        P = noisy(M, U, 0.7)
        self.assertEqual((P.min(), P.max()), (0, 1))

    def test_logit_normal(self):
        M = np.array([[0, 1]])
        Z = np.array([[1.0, -1.0]])
        np.testing.assert_array_equal(logit_normal(M, Z, 0), M)
        np.testing.assert_allclose(logit_normal(M, np.zeros_like(Z), 1), [[0.1, 0.9]])
        P = logit_normal(M, Z, 1)
        self.assertTrue(((0 < P) & (P < 1)).all())
        self.assertGreater(P[0, 0], P[0, 1])


class TestData(unittest.TestCase):
    def test_fields(self):
        f = Fields(np.random.default_rng(0))
        divB = f[Field('Bx_x')] + f[Field('By_y')] + f[Field('Bz_z')]
        self.assertLess(np.abs(divB).max(), 1e-10)
        self.assertLessEqual(np.abs(f[Field('rho')] - 1).max(), 0.5 + 1e-12)
        self.assertAlmostEqual(np.std([f[Field('v' + a)] for a in 'xyz']), 1)  # Standard deviation across all components.

    def test_simulate_shapes(self):
        rng = np.random.default_rng(0)
        for name, shapes in [('vdp', [(1500,)]), ('lv', [(1500,)] * 2), ('mhd', [(12 ** 3,), (3, 12 ** 3), (3, 12 ** 3)])]:
            exp = Experiment(name)
            data, ys = exp.simulate(exp.sample_params(rng), rng)
            with self.subTest(model=name):
                self.assertEqual([np.shape(y) for y in ys], shapes)

    def test_lorenz_derivatives_match_equations(self):
        rng = np.random.default_rng(0)
        exp = Experiment('lorenz')
        values = exp.sample_params(rng)
        data, ys = exp.simulate(values, rng, T=2, n=100)
        x, y, z = (data[Field(axis)] for axis in 'xyz')
        params = {str(p): v for p, v in values.items()}
        sigma, rho, beta = -params['neg_sigma'], params['rho'], -params['neg_beta']
        self.assertEqual(np.shape(ys), (3, 100))
        self.assertTrue(np.isfinite(ys).all())
        np.testing.assert_allclose(ys, [sigma * (y - x), rho * x - x * z - y, x * y - beta * z], atol=1e-10)

    def test_maxwell_fields(self):
        exp = Experiment('maxwell')
        rng = np.random.default_rng(0)
        data, (dE, dB, divE, divB) = exp.simulate(exp.sample_params(rng), rng)

        def curl(name):
            return np.array([data[Field(name + b + '_' + a)] - data[Field(name + a + '_' + b)]
                             for a, b in ('yz', 'zx', 'xy')])

        np.testing.assert_allclose(dE, curl('B'), atol=1e-12)
        np.testing.assert_allclose(dB, -curl('E'), atol=1e-12)
        np.testing.assert_allclose([divE, divB], 0, atol=1e-12)

    def test_navier_stokes_fields(self):
        exp = Experiment('navier_stokes')
        rng = np.random.default_rng(0)
        values = exp.sample_params(rng)
        data, (dv, divV) = exp.simulate(values, rng)
        nu = -next(v for p, v in values.items() if p.name == 'neg_nu')
        for i, b in enumerate('xyz'):
            advection = sum(data[Field('v' + a)] * data[Field(f'v{b}_{a}')] for a in 'xyz')
            laplacian = sum(data[Field(f'v{b}_{a}{a}')] for a in 'xyz')
            np.testing.assert_allclose(dv[i], -advection - data[Field('p_' + b)] + nu * laplacian, atol=1e-12)
        np.testing.assert_allclose(divV, 0, atol=1e-12)
        # The pressure makes the instantaneous acceleration divergence-free as well.
        dv_hat = np.fft.fftn(dv.reshape(data.K.shape), axes=(-3, -2, -1))
        div_dv = np.fft.ifftn(1j * (data.K * dv_hat).sum(0))
        np.testing.assert_allclose(div_dv, 0, atol=1e-12)


class TestEquation(unittest.TestCase):
    def test_structure(self):
        eq = Experiment('vdp', extra=True).eqs[0]
        s = eq.structure(eq.M)
        self.assertTrue(s['sympy'])
        self.assertEqual(s['zss'], 0)
        M = eq.M.copy()
        M[eq.G.rows.index('aff'), eq.G.cols.index('sq')] = 0
        M[eq.G.rows.index('aff'), eq.G.cols.index('sq2')] = 1  # sq -> sq2 gives the same formula with a different tree.
        M[eq.G.rows.index('sq2'), eq.G.cols.index('x')] = 1
        M[eq.G.rows.index('sq'), eq.G.cols.index('x')] = 0
        s = eq.structure(M)
        self.assertTrue(s['sympy'])
        self.assertEqual(s['zss'], 1)
        M[0] = 0
        self.assertIsNone(eq.structure(M))


class TestRun(unittest.TestCase):
    def test_lv_run_and_save(self):
        exp = Experiment('lv')
        alphas = np.array([0, 1.0])
        acc, zss, invalid = exp.run(repeats=2, trials=2, alphas=alphas)
        self.assertEqual(set(acc), {'dx', 'dy', 'system'})
        for p in acc:
            self.assertEqual(set(acc[p]), {'exact', 'sympy', 'zss=0', 'fit ls+lm', 'fit lm'})
            for c, v in acc[p].items():
                self.assertEqual(v.shape[0], 2)
                self.assertTrue((v[..., 0] == 1).all(), (p, c))  # Recovery succeeds for all criteria at zero noise.
            self.assertTrue((zss[p][..., 0] == 0).all())
        with tempfile.TemporaryDirectory() as d, mock.patch('symreg.experiment.FIG', Path(d)):
            exp.save(alphas, acc, zss)
            a, methods, z, acc2 = load('lv', 'exact_dict_system')
            with np.load(Path(d) / 'lv_results_exact_dict_system.npz') as archive:
                seconds = archive['recovery_seconds']
                self.assertEqual(seconds.shape, (2, 2, len(methods), len(alphas)))
                self.assertTrue((seconds > 0).all())
                np.testing.assert_array_equal(seconds, exp.recovery_seconds['dx'] + exp.recovery_seconds['dy'])
        np.testing.assert_array_equal(a, alphas)
        np.testing.assert_array_equal(z, zss['system'])
        np.testing.assert_array_equal(acc2['fit ls+lm'], acc['system']['fit ls+lm'])

    def test_seed(self):
        exp = Experiment('lv')
        r1, r2 = (exp.run(1, 2, np.array([0.8]), seed=5)[0]['system']['exact'] for _ in range(2))
        np.testing.assert_array_equal(r1, r2)


if __name__ == '__main__':
    unittest.main()
