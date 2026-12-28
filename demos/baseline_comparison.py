"""Plot recovery quality and wall time from the paired baseline experiment archives."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from symreg.models import MODELS
from symreg.plots import grid, label


DICTIONARIES = [('exact_dict', 'Exact dictionary'), ('extra_dict', 'Extended dictionary')]
CRITERIA = [('exact', 'Exact model recovery (%)'),
            ('fit_ls+lm', 'Successful fit, LS + LM (%)')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('figures/baselines'))
    parser.add_argument('--scatter-alpha', type=float, default=0.75, help='saved noise level for the scatter plot')
    parser.add_argument('--scatter-output', type=Path, help='scatter plot path, with extension selecting the format')
    args = parser.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey='row', layout='constrained')
    scatter, scatter_axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True, layout='constrained')
    markers = ('o', 'v', 's', 'P', '^', '<', '>', 'D', 'X')
    for column, (dictionary, title) in enumerate(DICTIONARIES):
        scores, elapsed = [], []
        for model, spec in MODELS.items():
            targets = [eq[0] for eq in spec['equations']]
            part = 'system' if len(targets) > 1 else targets[0]
            with np.load(args.results / f'{model}_results_{dictionary}_{part}.npz') as result:
                alphas, methods = result['alphas'], result['methods']
                scores.append([result[key].mean(axis=0) for key, _ in CRITERIA])
            for target in targets:
                with np.load(args.results / f'{model}_results_{dictionary}_{target}.npz') as result:
                    seconds = result['recovery_seconds']
                    elapsed.append(seconds.reshape(-1, len(methods), len(alphas)))

        accuracy = np.mean(scores, axis=0) * 100
        milliseconds = np.median(np.concatenate(elapsed), axis=0) * 1_000
        matches = np.flatnonzero(np.isclose(alphas, args.scatter_alpha))
        if len(matches) != 1:
            parser.error(f'--scatter-alpha must match one of the saved levels: {alphas.tolist()}')
        k = matches[0]
        for i, method in enumerate(methods):
            style = '--' if method.startswith('kmst') else '-'
            for row, values in enumerate((accuracy[0], milliseconds)):
                axes[row, column].plot(alphas, values[i], style, marker='o', markersize=4, label=label(method))
            if method == 'pcst_exact_prim':
                continue
            for row, criterion in enumerate(accuracy):
                scatter_axes[row, column].scatter(milliseconds[i, k], criterion[i, k], s=90,
                                                  marker=markers[i % len(markers)], label=label(method),
                                                  edgecolors='white', linewidths=0.6)
        axes[0, column].set(title=title, ylim=(-3, 104), yticks=np.arange(0, 101, 25))
        axes[1, column].set(yscale='log', xlabel=r'Noise level $\alpha$', xticks=alphas)
        for ax in axes[:, column]:
            grid(ax)
        scatter_axes[0, column].set_title(title)
        scatter_axes[1, column].set_xlabel('Median time per equation (ms)')
        for ax in scatter_axes[:, column]:
            ax.set(xscale='log', ylim=(-3, 104), yticks=np.arange(0, 101, 25))
            grid(ax)
    axes[0, 0].set_ylabel('Exact model recovery (%)')
    axes[1, 0].set_ylabel('Median time per equation (ms)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=5, frameon=False,
               fontsize=11)
    fig.savefig(args.results / 'baseline_comparison.png', dpi=150)
    plt.close(fig)
    for row, (_, ylabel) in enumerate(CRITERIA):
        scatter_axes[row, 0].set_ylabel(ylabel)
    scatter.suptitle(rf'Noise level $\alpha = {alphas[k]:g}$')
    scatter.legend(*scatter_axes[0, 0].get_legend_handles_labels(), loc='outside lower center',
                   ncols=4, frameon=False, fontsize=11)
    scatter.savefig(args.scatter_output or args.results / 'baseline_scatter.png', dpi=150)
    plt.close(scatter)


if __name__ == '__main__':
    main()
