# Build M from the model, perturb its entries, recover the tree, and validate it.
# Treat the equations in an ODE system separately. Each right-hand side has its own tree and M.
from pathlib import Path
from time import perf_counter

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.special import expit, ndtri
from tqdm import tqdm

from .fitting import canonical, fit, nonlinear_params
from .models import EXTRA, MODELS, Fields
from .recovery import METHODS, restore
from .trees import Grammar

FIT_METHODS = ['ls+lm', 'lm']
FIT_TOL = 1e-3  # A fit succeeds when NRMSE after refitting falls below this threshold.
FIG = Path('figures')  # Saved results (.npz) and figures.
LOGIT_CENTER = np.log(9)  # Reference probabilities 0.1 and 0.9.


class Equation:
    def __init__(self, target, formula, nodes, variables, types=None):
        root = next(n for n in nodes if formula.startswith(n.name + '('))
        self.target, self.formula, self.G = target, formula, Grammar(nodes, variables, types, root.ret)
        self.tree = self.G.parse(formula)
        self.M = self.G.to_matrix(self.tree)
        self.expr = self.G.to_sympy(self.tree)
        self.key = canonical(self.expr, self.G.params.values())
        assert str(self.G.from_matrix(self.M)) == formula
        self.cache = {}

    def structure(self, Mr):
        key = Mr.tobytes()
        if key not in self.cache:
            try:
                tree = self.G.from_matrix(Mr)
            except ValueError:
                self.cache[key] = None
            else:
                expr = self.G.to_sympy(tree)
                self.cache[key] = dict(tree=tree, expr=expr, zss=self.G.zss_distance(tree, self.tree),
                                       sympy=canonical(expr, self.G.params.values()) == self.key)
        return self.cache[key]


def noisy(M, U, alpha):
    N = M + alpha * U
    return (N - N.min()) / (N.max() - N.min())


def logit_normal(M, Z, alpha):
    if alpha == 0:
        return M.copy()
    # Match the uniform protocol's noise SD relative to the separation of the two centers.
    return expit(LOGIT_CENTER * ((2 * M - 1) + 2 * alpha * Z / np.sqrt(3)))


class Experiment:
    # Select a model from MODELS and use its exact dictionary or include extra nodes with extra=True.
    def __init__(self, name, extra=False, *, methods=METHODS):
        self.name, self.model = name, MODELS[name]
        self.dict = 'extra_dict' if extra else 'exact_dict'
        m = self.model
        self.eqs = [Equation(t, f, nodes + m.get('extra', EXTRA) * extra, m['variables'], m.get('types'))
                    for t, f, nodes in m['equations']]
        self.prior = {p: v for eq in self.eqs for p, v in eq.G.prior.items()}
        self.parts = [eq.target for eq in self.eqs] + ['system'] * (len(self.eqs) > 1)
        self.methods = tuple(methods)
        self.recovery_seconds = {}

    def sample_params(self, rng):
        return {p: m + s * rng.standard_normal() for p, (m, s) in self.prior.items()}

    def simulate(self, values, rng, T=60.0, n=1500):
        # Use exact right-hand-side values as targets.
        if 'ic' not in self.model:
            data = Fields(rng, model=self.name)
        else:
            symbols = self.eqs[0].G.symbols
            has_t = self.model['variables'][-1] == 't'
            args = lambda t, s: (*s, t) if has_t else (*s,)
            fs = [sp.lambdify([*symbols, *values], eq.expr, 'numpy') for eq in self.eqs]
            v = list(values.values())
            rhs = lambda t, s: self.model['ode'](s, [f(*args(t, s), *v) for f in fs])
            ts = np.linspace(0, T, n)
            sol = solve_ivp(rhs, (0, T), rng.uniform(*self.model['ic'], len(self.model['variables']) - has_t),
                            t_eval=ts, method='LSODA', rtol=1e-9, atol=1e-9)
            data = dict(zip(symbols, args(ts, sol.y)))
        return data, [eq.G.evaluate(eq.tree, data, values) for eq in self.eqs]

    def run(self, repeats, trials, alphas, seed=0, *, noise='uniform', time_recovery=True):
        # Return acc[part][criterion] and zss[part] with axes [repeat, algorithm, alpha], plus the number of invalid trees.
        # For a system, every equation must succeed on the same trial. Sum zss over equations.
        rng = np.random.default_rng(seed)
        perturb = {'uniform': noisy, 'logit-normal': logit_normal}[noise]
        crit = ['exact', 'sympy', 'zss=0'] + [f'fit {m}' for m in FIT_METHODS]
        shape = (len(self.methods), len(alphas))
        acc = {p: np.zeros((repeats, len(crit), *shape)) for p in self.parts}
        zss_mean = {p: np.zeros((repeats, *shape)) for p in self.parts}
        self.recovery_seconds = {p: np.zeros((repeats, trials, *shape)) for p in self.parts} if time_recovery else {}
        invalid = 0
        for r in tqdm(range(repeats), desc=f'{self.name} {self.dict}'):
            data, ys = self.simulate(self.sample_params(rng), rng)
            fits = {}
            for trial in range(trials):
                hits, dists = [], []
                for eq, y in zip(self.eqs, ys):
                    U = rng.uniform(-1, 1, eq.M.shape)  # Scale the same noise draw by each alpha.
                    if noise == 'logit-normal':
                        # Pair the entrywise quantiles and keep the RNG state identical for the data.
                        q = (U + 1) / 2
                        U = ndtri(np.clip(q, np.finfo(float).eps, 1 - np.finfo(float).eps))
                    h, d = np.zeros((len(crit), *shape)), np.zeros(shape)
                    for k, alpha in enumerate(alphas):
                        P = perturb(eq.M, U, alpha)
                        for a, method in enumerate(self.methods):
                            if time_recovery:
                                start = perf_counter()
                            Mr = restore(method, P, eq.G.ins, eq.G.types)
                            if time_recovery:
                                seconds = perf_counter() - start
                                self.recovery_seconds[eq.target][r, trial, a, k] = seconds
                                if len(self.eqs) > 1:
                                    self.recovery_seconds['system'][r, trial, a, k] += seconds
                            s = eq.structure(Mr)
                            if s is None:
                                invalid += 1
                                d[a, k] = len(eq.tree)
                                continue
                            fitted = []
                            for fm in FIT_METHODS:
                                key = (eq.target, Mr.tobytes(), fm)
                                if key not in fits:
                                    fits[key] = fit(s['expr'], data, y, eq.G.prior, fm)[0]
                                fitted.append(fits[key] < FIT_TOL)
                            h[:, a, k] = [np.array_equal(Mr, eq.M), s['sympy'], s['zss'] == 0, *fitted]
                            d[a, k] = s['zss']
                    hits.append(h)
                    dists.append(d)
                for p, h, d in zip(self.parts, hits + [np.prod(hits, 0)], dists + [np.sum(dists, 0)]):
                    acc[p][r] += h
                    zss_mean[p][r] += d
        return ({p: dict(zip(crit, acc[p].swapaxes(0, 1) / trials)) for p in self.parts},
                {p: v / trials for p, v in zss_mean.items()}, invalid)

    def save(self, alphas, acc, zss_mean):
        FIG.mkdir(parents=True, exist_ok=True)
        for p in acc:
            values = {k.replace(' ', '_'): v for k, v in acc[p].items()}
            if p in self.recovery_seconds:
                # Axes: repeat, noise trial, method, alpha. System time sums the equation times.
                values['recovery_seconds'] = self.recovery_seconds[p]
            np.savez(FIG / f'{self.name}_results_{self.dict}_{p}.npz', alphas=alphas, methods=self.methods,
                     zss=zss_mean[p], **values)

    def describe(self):
        lines = []
        for eq in self.eqs:
            theta = nonlinear_params(eq.expr, eq.G.params.values())
            lines += [f'{eq.target} = {eq.formula}', f'sympy: {eq.expr}',
                      f'nonlinear params: {theta} | linear: {sorted(set(eq.G.params.values()) - set(theta), key=str)}',
                      f'canonical basis: {sorted(map(str, eq.key))}',
                      f'M rows {eq.G.rows} cols {eq.G.cols}', str(eq.M)]
        return '\n'.join(lines)


def load(name, tag):
    # tag = '<dictionary>_<part>'. Return alphas, methods, zss, and acc[criterion].
    with np.load(FIG / f'{name}_results_{tag}.npz') as archive:
        d = {key: archive[key] for key in archive.files if key != 'recovery_seconds'}
    return d.pop('alphas'), d.pop('methods'), d.pop('zss'), {k.replace('_', ' '): v for k, v in d.items()}


def table(alphas, acc, methods=METHODS, every=8):
    # Mean accuracy across repeats for each criterion at selected alpha values.
    step = max(1, len(alphas) // every)
    rows = ['alpha: ' + str(alphas[::step].round(2).tolist())]
    for c, v in acc.items():
        rows.append(f'{c:>10}: ' + str({m: v[:, a].mean(0)[::step].round(2).tolist() for a, m in enumerate(methods)}))
    return '\n'.join(rows)
