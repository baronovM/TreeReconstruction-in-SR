# Plot the paired comparison saved by demos.<model> for the two noise schemes.
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from symreg import experiment
from symreg.plots import grid

MODELS = {'vdp': 'Van der Pol', 'lv': 'Lotka–Volterra', 'lorenz': 'Lorenz',
          'mhd': 'MHD', 'maxwell': 'Maxwell', 'navier_stokes': 'Navier–Stokes'}


def main():
    parser = argparse.ArgumentParser(description='Plot exact recovery by Prim for both noise schemes')
    parser.add_argument('--results', type=Path, default=Path('figures/logit-normal-comparison'))
    parser.add_argument('--output', type=Path, default=Path('paper/figures/noise_comparison.pdf'))
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), sharex=True, sharey=True,
                             layout='constrained')
    for (model, title), ax in zip(MODELS.items(), axes.flat):
        part = 'ddx' if model == 'vdp' else 'system'
        ax.set_title(title, fontsize=12)
        grid(ax)
        for dictionary, color, label in [('exact_dict', '#236b9e', 'Exact dictionary'),
                                         ('extra_dict', '#b55c16', 'Extended dictionary')]:
            for noise, style, marker in [('uniform', '-', 'o'), ('logit-normal', '--', '^')]:
                experiment.FIG = args.results / noise
                alphas, methods, _, acc = experiment.load(model, f'{dictionary}_{part}')
                prim = list(methods).index('prim')
                rates = acc['exact'][:, prim].mean(axis=0)
                ax.plot(alphas, rates * 100, style, color=color, marker=marker,
                        markersize=3, linewidth=1.5, label=f'{label}, {noise}')
        ax.set_xticks(np.arange(0, 1.01, 0.2))
        ax.set_yticks(np.arange(0, 101, 25))
        ax.tick_params(labelsize=9)
    fig.supxlabel(r'Noise level $\alpha$', fontsize=11)
    fig.supylabel('Exact recovery (%)', fontsize=11)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center',
               ncols=2, fontsize=9, frameon=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output)
    plt.close(fig)


if __name__ == '__main__':
    main()
