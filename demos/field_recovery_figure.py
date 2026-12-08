"""Reproduce the paper's field comparison: python -m demos.field_recovery_figure."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from deap import gp
from scipy.ndimage import map_coordinates
from sympy import Symbol

from symreg.experiment import Experiment, noisy
from symreg.fitting import fit
from symreg.recovery import restore


CASES = (
    ('navier_stokes', 'Navier–Stokes', 'dv', 'v', 4, r'\mathbf{v}', r'v_z'),
    ('maxwell', 'Maxwell', 'dE', 'B', 4, r'\mathbf{B}', r'E_z'),
    ('mhd', 'Isothermal MHD', 'dB', 'B', 1, r'\mathbf{B}', r'B_z'),
)
ALPHA = 0.7
SIDE = 2 * np.pi
INK = '#203046'
EXTRA = '#a64b24'


def draw_slice(ax, field, limits, cmap, *, show_y=False, arrows=None):
    n = field.shape[0]
    samples = (np.arange(180) + 0.5) * n / 180
    mesh = np.meshgrid(samples, samples, indexing='ij')
    smooth = map_coordinates(field, mesh, order=3, mode='grid-wrap')
    im = ax.imshow(smooth.T, origin='lower', extent=(0, SIDE, 0, SIDE), cmap=cmap,
                   vmin=limits[0], vmax=limits[1], interpolation='nearest')
    if arrows is not None:
        x, y = np.meshgrid(np.arange(n) * SIDE / n, np.arange(n) * SIDE / n, indexing='ij')
        interior = np.s_[1::2, 1::2]
        u, v = arrows[:, 1::2, 1::2]
        ax.quiver(x[interior], y[interior], u, v, color='white', pivot='mid', scale=8 * np.hypot(u, v).max(),
                  width=.009, linewidth=.45, edgecolor=INK)
    ticks = [r'$0$', r'$\pi$', r'$2\pi$']
    ax.set_xticks([0, np.pi, SIDE], ticks)
    ax.set_yticks([0, np.pi, SIDE], ticks if show_y else ['', '', ''])
    ax.tick_params(length=2, pad=2, labelsize=10, colors=INK)
    for spine in ax.spines.values():
        spine.set_color('#a0a9b5')
    return im


def scale_bar(fig, ax, im, ticks):
    cax = ax.inset_axes([.09, -.31, .82, .055])
    bar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks, format='%.1f')
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2, labelsize=9, colors=INK)


def draw_recovered(ax, tree, extra, distance, error):
    nodes, edges, labels = gp.graph(tree)
    children = {i: [b for a, b in edges if a == i] for i in nodes}
    pos = {}
    next_leaf = iter(range(len(nodes)))

    def layout(i, depth):
        x = np.mean([layout(j, depth + 1) for j in children[i]]) if children[i] else next(next_leaf)
        pos[i] = (x, -depth)
        return x

    layout(0, 0)
    for a, b in edges:
        ax.plot(*np.array([pos[a], pos[b]]).T, color='#adbacb', lw=1.5, zorder=0)
    notation = {'rho': r'$\rho$', 'sq': r'$\otimes$', 'cross': r'$\times$', 'add': r'$\Sigma$',
                'curl_v': 'curl', 'divT': 'div', 'curl2': r'curl$^{\prime}$', 'grad2': r'grad$^{\prime}$'}
    for i, label in labels.items():
        leaf = not children[i]
        fill, edge = ('#eef3f8', '#95a8bc') if leaf else ('#e1eaf5', '#6483a9')
        if label in extra:
            fill, edge = '#fbe8dc', EXTRA
        ax.text(*pos[i], notation.get(label, label), ha='center', va='center', color=INK, fontsize=11,
                bbox=dict(boxstyle='round,pad=.22', fc=fill, ec=edge, lw=.9))
    right = max(x for x, _ in pos.values())
    ax.set_xlim(-.65, right + .65)
    ax.set_ylim(min(y for _, y in pos.values()) - .55, .55)
    ax.set_axis_off()
    ax.text(.5, -.11, f'TED = {distance:g}   |   NRMSE = {error:.3f}', transform=ax.transAxes,
            ha='center', va='top', fontsize=10, color=INK)


def main():
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif', 'pdf.fonttype': 42})
    fig, grid = plt.subplots(3, 4, figsize=(10.8, 8.6), width_ratios=(1, 1, 1, 1.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.10, top=.91, wspace=.23, hspace=.60)
    for ax, title in zip(grid[0], ('Input field', 'Exact RHS', 'RHS after fitting', 'Recovered tree')):
        ax.text(.5, 1.24, title, transform=ax.transAxes, ha='center', fontsize=15, color=INK)
    for axes, (name, title, target, original, seed, vector, component) in zip(grid, CASES):
        exp = Experiment(name, extra=True)
        index = exp.parts.index(target)
        eq = exp.eqs[index]
        rng = np.random.default_rng(0)
        data, targets = exp.simulate(exp.sample_params(rng), rng)
        u = np.random.default_rng(seed).uniform(-1, 1, eq.M.shape)
        recovered = restore('prim', noisy(eq.M, u, ALPHA), eq.G.ins, eq.G.types)
        model = eq.structure(recovered)
        y = targets[index]
        error, params = fit(model['expr'], data, y, eq.G.prior)
        fitted = np.broadcast_to(eq.G.evaluate(model['tree'], data, params), y.shape)
        np.testing.assert_allclose(error, np.sqrt(np.mean((fitted - y) ** 2)) / y.std())

        shape = data.K.shape[1:]
        z = shape[2] // 2
        field = np.stack([data[Symbol(original + direction)].reshape(shape)[:, :, z] for direction in 'xyz'])
        exact, pred = (a[2].reshape(shape)[:, :, z] for a in (y, fitted))
        norm = np.linalg.norm(field, axis=0)
        vmax = np.ceil(norm.max())
        bound = np.ceil(max(np.abs(exact).max(), np.abs(pred).max()))
        im = draw_slice(axes[0], norm, (0, vmax), 'cividis', show_y=True, arrows=field[:2])
        rhs = draw_slice(axes[1], exact, (-bound, bound), 'RdBu_r')
        draw_slice(axes[2], pred, (-bound, bound), 'RdBu_r')
        scale_bar(fig, axes[0], im, [0, vmax])
        scale_bar(fig, axes[1], rhs, [-bound, 0, bound])
        for ax, subtitle in zip(axes, (rf'$\Vert{vector}\Vert$', rf'$\partial_t {component}$',
                                      rf'$\widehat{{\partial_t {component}}}$')):
            ax.set_title(subtitle, fontsize=13, color=INK, pad=5)
        axes[0].set_ylabel(title, fontsize=13, color=INK, labelpad=9)
        draw_recovered(axes[3], model['tree'], {node.name for node in exp.model['extra']}, model['zss'], error)
        print(f'{name}: {model["tree"]}, TED={model["zss"]:g}, NRMSE={error:.6g}')

    output = Path(__file__).resolve().parents[1] / 'paper' / 'figures' / 'field_recovery.pdf'
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.close(fig)


if __name__ == '__main__':
    main()
