# Physical model definitions and synthetic data for spatial field models.
import numpy as np

from .trees import AXES, E, Node


# Extra dictionary nodes absent from the true model.
EXTRA = [Node('aff2', 'aff', 1, [('b0', 0.0, 0.0), ('b1', 1.0, 0.0)]), Node('mul2', 'mul', 2), Node('sq2', 'sq', 1)]
DIFFERENTIAL_EXTRA = [Node('grad2', 'grad', 1, sig='S>V'), Node('div2', 'div', 1, sig='V>S'),
                      Node('curl2', 'curl', 1, sig='V>V')]
VECTOR_EXTRA = [*DIFFERENTIAL_EXTRA, Node('cross2', 'cross', 2, sig='VV>V'),
                Node('dot', 'dot', 2, sig='VV>S')]
# equations contains (target, formula with arguments in M column order, dictionary nodes). types lists variable types.
# ode computes the state derivative from state s and right-hand-side values ys. 't' is the last variable.
# A model without ic uses a snapshot of smooth random spatial fields (Fields).
MODELS = {
    # ẍ = mu (1 - x²) ẋ - x + A sin(omega t). mu and A are linear, and omega is nonlinear.
    'vdp': dict(title='Forced Van der Pol', variables=['x', 'dx', 't'], ic=(-2, 2),
                ode=lambda s, ys: [s[1], *ys],
                equations=[('ddx', 'add3(mul(aff(sq(x)), dx), sin(t), x)', [
                    Node('add3', 'lin', 3, [('mu', 8.53, 0.5), ('A', 1.2, 0.1), ('c_x', -1.0, 0.0)]),
                    Node('mul', 'mul', 2),
                    Node('aff', 'aff', 1, [('a0', 1.0, 0.0), ('a1', -1.0, 0.0)]),
                    Node('sq', 'sq', 1),
                    Node('sin', 'sin', 1, [('omega', 0.63, 0.02)]),
                ])]),
    # ẋ = x (alpha + beta y), ẏ = y (gamma + delta x). All parameters are linear, with beta, gamma < 0.
    'lv': dict(title='Lotka-Volterra', variables=['x', 'y'], ic=(1, 10),
               ode=lambda s, ys: ys,
               equations=[
                   ('dx', 'mul(aff(y), x)', [Node('mul', 'mul', 2),
                                              Node('aff', 'aff', 1, [('alpha', 1.1, 0.1), ('beta', -0.4, 0.04)])]),
                   ('dy', 'mul(aff(x), y)', [Node('mul', 'mul', 2),
                                              Node('aff', 'aff', 1, [('gamma', -0.4, 0.04), ('delta', 0.1, 0.01)])]),
               ]),
    # ẋ = σ(y - x), ẏ = ρx - xz - y, ż = xy - βz
    'lorenz': dict(title='Lorenz', variables=['x', 'y', 'z'], ic=(1, 10),
                   ode=lambda s, ys: ys,
                   equations=[
                       ('dx', 'sub(x, y)', [Node('sub', 'sub', 2, [('neg_sigma', -10.0, 0.5)])]),
                       ('dy', 'add3(mul(x, z), x, y)', [
                           Node('add3', 'lin', 3, [('c_xz', -1.0, 0.0), ('rho', 28.0, 1.0), ('c_y', -1.0, 0.0)]),
                           Node('mul', 'mul', 2),
                       ]),
                       ('dz', 'add(mul(x, y), z)', [
                           Node('add', 'lin', 2, [('c_xy', 1.0, 0.0), ('neg_beta', -8 / 3, 0.1)]),
                           Node('mul', 'mul', 2),
                       ]),
                   ]),
    # Isothermal MHD (The Well): ∂ρ/∂t = -∇·(ρv), ∂(ρv)/∂t = -∇·(ρvv - BB) - c²∇ρ, ∂B/∂t = ∇×(v×B)
    'mhd': dict(title='Isothermal MHD', variables=['rho', 'v', 'B'], types='SVV',
                equations=[
                    ('drho', 'div(mul(rho, v))', [Node('div', 'div', 1, [('k_rho', -1.0, 0.0)], 'V>S'),
                                                  Node('mul', 'mul', 2, sig='SV>V')]),
                    ('dm', 'add(divT(sub(outer(mul(rho, v), v), sq(B))), grad(rho))', [
                        Node('add', 'lin', 2, [('k_m', -1.0, 0.0), ('c_p', -1.0, 0.1)], 'VV>V'),
                        Node('divT', 'div', 1, sig='T>V'),
                        Node('sub', 'lin', 2, [('k_v', 1.0, 0.0), ('k_B', -1.0, 0.0)], 'TT>T'),
                        Node('outer', 'outer', 2, sig='VV>T'),
                        Node('mul', 'mul', 2, sig='SV>V'),
                        Node('sq', 'sq', 1, sig='V>T'),
                        Node('grad', 'grad', 1, sig='S>V'),
                    ]),
                    ('dB', 'curl(cross(v, B))', [Node('curl', 'curl', 1, sig='V>V'),
                                                 Node('cross', 'cross', 2, sig='VV>V')]),
                ],
                extra=VECTOR_EXTRA),
    # Vacuum Maxwell equations in units with c = 1.
    'maxwell': dict(title='Vacuum Maxwell', variables=['E', 'B'], types='VV',
                    equations=[
                        ('dE', 'curl(B)', [Node('curl', 'curl', 1, sig='V>V')]),
                        ('dB', 'curl(E)', [Node('curl', 'curl', 1, [('faraday', -1.0, 0.0)], 'V>V')]),
                        ('divE', 'div(E)', [Node('div', 'div', 1, sig='V>S')]),
                        ('divB', 'div(B)', [Node('div', 'div', 1, sig='V>S')]),
                    ],
                    extra=VECTOR_EXTRA),
    # Incompressible Navier-Stokes with kinematic pressure p and viscosity nu.
    # v_t = -div(v⊗v) - grad(p) - nu curl(curl(v)), div(v) = 0.
    'navier_stokes': dict(title='Incompressible Navier–Stokes', variables=['p', 'v'], types='SV',
                         equations=[
                             ('dv', 'add(divT(sq(v)), grad(p), curl(curl_v(v)))', [
                                 Node('add', 'lin', 3, [('advection', -1.0, 0.0), ('pressure', -1.0, 0.0),
                                                       ('neg_nu', -0.1, 0.01)], 'VVV>V'),
                                 Node('divT', 'div', 1, sig='T>V'),
                                 Node('sq', 'sq', 1, sig='V>T'),
                                 Node('grad', 'grad', 1, sig='S>V'),
                                 Node('curl', 'curl', 1, sig='V>V'),
                                 Node('curl_v', 'curl', 1, sig='V>V'),
                             ]),
                             ('divV', 'div(v)', [Node('div', 'div', 1, sig='V>S')]),
                         ],
                         extra=DIFFERENTIAL_EXTRA),
}


class Fields(dict):
    # Smooth random periodic fields on an n³ grid with modes |k| <= kmax.
    # Derivatives are computed spectrally on demand, e.g., data[Field('vx_y')] = ∂vx/∂y. e_i are component indicators.
    def __init__(self, rng, n=12, kmax=3, *, model='mhd'):
        k = np.fft.fftfreq(n, 1 / n)
        self.K = np.stack(np.meshgrid(k, k, k, indexing='ij'))
        low = np.linalg.norm(self.K, axis=0) <= kmax
        k2 = (self.K ** 2).sum(0)
        denominator = np.maximum(k2, 1)
        real = lambda f: np.fft.ifftn(f, axes=(-3, -2, -1)).real

        def sample(project=False):
            f = np.fft.fftn(rng.standard_normal((3, n, n, n)), axes=(1, 2, 3)) * low
            if project:
                f -= self.K * (self.K * f).sum(0) / denominator
            return f

        self.hat = {}
        if model == 'mhd':
            vectors = {'v': sample(), 'B': sample(project=True)}
            r = sample()[0]
            rho = r / (2 * np.abs(real(r)).max())  # |δρ| <= 0.5
            rho[0, 0, 0] += n ** 3
            self.hat['rho'] = rho
        elif model == 'maxwell':
            vectors = {name: sample(project=True) for name in ('E', 'B')}
        elif model == 'navier_stokes':
            low &= 4 * np.abs(self.K).max(0) < n  # Products v_i v_j must lie below the Nyquist frequency.
            vectors = {'v': sample(project=True)}
        else:
            raise ValueError(f'unknown field model: {model}')

        for name, f in vectors.items():
            f /= real(f).std()
            self.hat.update({name + x: f[i] for i, x in enumerate(AXES)})
        if model == 'navier_stokes':
            v = real(vectors['v'])
            flux = np.fft.fftn(v[:, None] * v[None, :], axes=(-3, -2, -1))
            # Solve Δp = -div(div(v⊗v)) with zero mean on the periodic grid.
            self.hat['p'] = -np.einsum('i...,j...,ij...->...', self.K, self.K, flux) / denominator
        super().__init__({e: np.eye(3)[:, [i]] for i, e in enumerate(E)})

    def __missing__(self, s):
        base, _, axes = s.name.partition('_')
        self[s] = np.fft.ifftn(self.hat[base] * np.prod([1j * self.K[AXES.index(a)] for a in axes], 0)).real.ravel()
        return self[s]
