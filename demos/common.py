# Shared experiment runner. Each model file sets its defaults,
# which the CLI can override. --quick saves a short run in figures/quick and preserves the main results.
import argparse
from pathlib import Path

import numpy as np

from symreg import experiment
from symreg.experiment import Experiment, table
from symreg.plots import plot_accuracy, plot_phase, plot_tree
from symreg.recovery import BASELINES, METHODS


def run_model(name, repeats, trials, alphas):
    ap = argparse.ArgumentParser(description=f'{name}: noise in M -> tree recovery -> accuracy vs noise level')
    ap.add_argument('--repeats', type=int, default=repeats, help='new parameters and data')
    ap.add_argument('--trials', type=int, default=trials, help='noise realizations per repeat')
    ap.add_argument('--alphas', type=int, default=alphas, help='noise levels in [0, 1]')
    ap.add_argument('--noise', choices=('uniform', 'logit-normal'), default='uniform')
    ap.add_argument('--output-dir', type=Path, help='directory for figures and result archives')
    ap.add_argument('--no-plots', action='store_true', help='save result archives only')
    ap.add_argument('--baselines', action='store_true', help='include exact ILP and exact PCST + Prim')
    ap.add_argument('--quick', action='store_true', help='2 x 2 x 11, results go to figures/quick')
    args = ap.parse_args()
    if args.quick:
        args.repeats, args.trials, args.alphas = 2, 2, 11
        experiment.FIG = Path('figures/quick')
    if args.baselines:
        experiment.FIG /= 'baselines'
    if args.noise != 'uniform':
        experiment.FIG /= args.noise
    if args.output_dir is not None:
        experiment.FIG = args.output_dir
    experiment.FIG.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1)
    exp = Experiment(name)
    print(exp.describe())
    if not args.no_plots:
        if 'ic' in exp.model:
            plot_phase(exp, rng)
        plot_tree(exp, rng)

    alphas = np.linspace(0, 1, args.alphas)
    methods = METHODS + BASELINES if args.baselines else METHODS
    for extra in (False, True):
        exp = Experiment(name, extra, methods=methods)
        acc, zss, invalid = exp.run(args.repeats, args.trials, alphas, noise=args.noise)
        exp.save(alphas, acc, zss)
        print(f'{exp.dict}: invalid reconstructions: {invalid}')
        for p in acc:
            if not args.no_plots:
                plot_accuracy(name, f'{exp.dict}_{p}', alphas, acc[p], zss[p], methods)
            print(exp.dict, p)
            print(table(alphas, acc[p], methods))
    print('figures and .npz:', experiment.FIG)
