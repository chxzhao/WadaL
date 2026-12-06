#!/usr/bin/env python3
"""Regenerate the eight colour power figures from the corrected all-empirical point CSVs."""
from pathlib import Path
import os, hashlib, json

import argparse
parser = argparse.ArgumentParser(description='Draw the eight Monte Carlo power figures.')
parser.add_argument('output',type=Path)
ROOT = parser.parse_args().output.resolve()
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib-cache'))
os.environ.setdefault('XDG_CACHE_HOME', str(ROOT / '.font-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

METHODS = ['PY', 'MAX', 'COM', 'MAX2', 'max-k', 'adaL', 'WadaL']
LAWS = ['normal', 't5', 'mixnorm', 'chisq10']
TITLES = [r'(a) Gaussian', r'(b) Standardized $t_5$',
          r'(c) Mixture normal', r'(d) Standardized $\chi^2_{10}$']
# Each method has a unique dash pattern and a unique point symbol.
# Sparse symbols identify overlapping curves; all 200 points form each line.
STYLES = {
    'PY':    dict(linestyle=(0, (8, 2.5)), marker='o'),
    'MAX':   dict(linestyle=(0, (3, 2)), marker='s'),
    'COM':   dict(linestyle=(0, (1, 1.8)), marker='^'),
    'MAX2':  dict(linestyle=(0, (7, 2, 1.2, 2)), marker='D'),
    'max-k': dict(linestyle=(0, (6, 1.8, 1, 1.8, 1, 1.8)), marker='v'),
    'adaL':  dict(linestyle=(0, (5, 1.3)), marker='x'),
    'WadaL': dict(linestyle='solid', marker='P'),
}

COLORS = {
    'PY': '#777777', 'MAX': '#555555', 'COM': '#222222',
    'MAX2': '#E69F00', 'max-k': '#009E73',
    'adaL': '#0072B2', 'WadaL': '#D62728',
}

plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 10.5, 'axes.labelsize': 10.5, 'axes.titlesize': 10.8,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .65, 'grid.linewidth': .4,
    'xtick.major.width': .65, 'ytick.major.width': .65,
    'xtick.major.size': 3, 'ytick.major.size': 3,
    'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    'lines.dash_capstyle': 'butt', 'lines.solid_capstyle': 'butt',
})

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
FIGURES = ROOT / 'figures'
DATA = FIGURES / 'data'
QA = ROOT / 'checks'
QA.mkdir(exist_ok=True)
manifest = []

for mode in ['calibrated', 'native']:
    for model in range(1, 5):
        number = str(model) if mode == 'calibrated' else 'A' + str(model)
        word = 'adjusted' if mode == 'calibrated' else 'native'
        stem = f'figure_{number}_model{model}_{word}'
        csv = DATA / (stem + '.csv')
        data_hash = sha(csv)
        data = pd.read_csv(csv)
        assert len(data) == 5600
        assert set(data['method']) == set(METHODS)
        assert set(data['law']) == set(LAWS)
        assert data['N'].eq(200).all() and data['T'].eq(100).all()
        assert data['mode'].eq(mode).all() and data['model'].eq(model).all()
        assert data['rate'].between(0, 1).all()
        assert np.allclose(data['rate'], data['rejections'] / data['n'],
                           atol=1e-14, rtol=0)
        fig, axes = plt.subplots(2, 2, figsize=(6.7, 4.8),
                                 sharex=True, sharey=True)
        handles = {}
        plotted = []
        for ax, law, title in zip(axes.flat, LAWS, TITLES):
            for i, method in enumerate(METHODS):
                curve = data[(data['law'] == law) &
                             (data['method'] == method)].sort_values('m')
                x = curve['m'].to_numpy()
                y = curve['rate'].to_numpy()
                assert np.array_equal(x, np.arange(1, 201))
                # Offsets distribute symbols across nearly coincident curves.
                marks = np.unique([0, *range(8 + 2*i, 200, 25), 199]).tolist()
                handle, = ax.plot(x, y, color=COLORS[method],
                    linewidth=1.3 if method == 'WadaL' else .95,
                    markersize=3.0, markerfacecolor='white',
                    markeredgecolor=COLORS[method], markeredgewidth=.65,
                    markevery=marks, label=method, **STYLES[method])
                assert np.array_equal(handle.get_xdata(), x)
                assert np.array_equal(handle.get_ydata(), y)
                handles[method] = handle
                plotted.append(dict(law=law, method=method,
                    points=len(x), line_data_exact=True, marker_indices=marks))
            ax.set_title(title, pad=5)
            ax.set_xlim(1, 200)
            ax.set_ylim(0, 1)
            ax.set_xticks([1, 50, 100, 150, 200])
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            ax.grid(axis='y', color='0.88')
            ax.set_axisbelow(True)
        for ax in axes[:, 0]:
            ax.set_ylabel('Rejection probability', labelpad=3)
        for ax in axes[1, :]:
            ax.set_xlabel(r'Number of nonzero alphas, $m$', labelpad=3)
        legend_methods = [METHODS[i] for i in [0, 4, 1, 5, 2, 6, 3]]
        fig.legend([handles[m] for m in legend_methods], legend_methods,
            ncol=4, loc='lower center', bbox_to_anchor=(.51, .012),
            frameon=False, columnspacing=1.25, handlelength=3.2,
            handletextpad=.55, labelspacing=.35, borderaxespad=0,
            numpoints=1)
        fig.subplots_adjust(left=.085, right=.97, top=.94, bottom=.225,
                            wspace=.16, hspace=.40)
        pdf = FIGURES / (stem + '.pdf')
        fig.savefig(pdf, metadata={'Title': f'{word.capitalize()} power, Model {model}',
                                  'Creator': 'plot_figures.py'})
        plt.close(fig)
        assert sha(csv) == data_hash
        manifest.append(dict(stem=stem, model=model, mode=mode,
            data_sha256=data_hash, pdf_sha256=sha(pdf), curves=plotted,
            dimensions_inches=[6.7, 4.8], colors=COLORS,
            all_200_points=True, smoothing=False))

(QA / 'figure_manifest.json').write_text(json.dumps({
    'style': STYLES, 'colors': COLORS, 'methods': METHODS, 'laws': LAWS,
    'total_curve_points': sum(c['points'] for f in manifest for c in f['curves']),
    'figures': manifest}, indent=2))
print('Regenerated 8 colour vector PDFs with distinct line and marker styles; all 44,800 curve points unchanged.')
