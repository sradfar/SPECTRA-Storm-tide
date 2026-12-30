"""Figure 5 and Figures S1-S13: spatial coherence of SPECTRA ensembles against ADCIRC."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from style import DATA, OUT, PAGE_W, DPI

G = 49
ADCIRC_LABEL = 'ADCIRC simulation'
SCAT = [('obs_corr', 'pred_corr_median', 'Pairwise correlation\n(ensemble median)', (0, 1), 'ADCIRC corr', 'SPECTRA corr_median'),
        ('obs_corr', 'pred_corr_samp_mean', 'Pairwise correlation\n(per-sample mean)', (0, 1), 'ADCIRC corr', 'SPECTRA corr_samp_mean'),
        ('obs_joint_prob', 'pred_joint_samp_mean', 'Joint exceedance (top 5%)\n(per-sample mean)', (0, 0.10), 'ADCIRC joint_prob', 'SPECTRA joint_samp_mean')]
HEAT = [('obs_corr', ADCIRC_LABEL), ('pred_corr_median', 'Ensemble median'), ('pred_corr_samp_mean', 'Per-sample mean')]


ORIG = dict(font=9, title=9.5, label=9, tick=8, legend=8, note=7.5, letter=9, head=11)


K = [1.0]


def style(k):
    """Set the font sizes; k scales the reference sizes in ORIG."""
    K[0] = k
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'],
                         'font.size': 9 * k, 'axes.titlesize': 9.5 * k, 'axes.titleweight': 'bold',
                         'axes.labelsize': 9 * k, 'xtick.labelsize': 8 * k, 'ytick.labelsize': 8 * k,
                         'legend.fontsize': 8 * k, 'axes.spines.top': False,
                         'axes.spines.right': False})


def to_matrix(p, col):
    M = np.full((G, G), np.nan)
    np.fill_diagonal(M, 1.0)
    i, j = p['i'].to_numpy(int), p['j'].to_numpy(int)
    M[i, j] = p[col]; M[j, i] = p[col]
    return M


def heatmaps(axes, cax, p, ylabel=True):
    for n, (ax, (col, ttl)) in enumerate(zip(axes, HEAT)):
        im = ax.imshow(to_matrix(p, col), vmin=0, vmax=1, cmap='RdYlBu_r', origin='lower', aspect='equal')
        ax.set_title(ttl, pad=4 * K[0])
        ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 10, 20, 30, 40])
        ax.tick_params(pad=3.5 * K[0])
        ax.set_xlabel('Gauge j')
        if n == 0 and ylabel:
            ax.set_ylabel('Gauge i')
    cb = plt.colorbar(im, cax=cax, ticks=np.arange(0, 1.0001, 0.2)); cb.set_label('Pairwise correlation')


def scatters(axes, cax, p, k):
    for ax, (xc, yc, ttl, lim, xl, yl) in zip(axes, SCAT):
        x, y = p[xc].to_numpy(), p[yc].to_numpy()
        hb = ax.hexbin(x, y, gridsize=40, cmap='Reds', mincnt=1, extent=(lim[0], lim[1], lim[0], lim[1]))
        ax.plot(lim, lim, 'k--', lw=0.8, alpha=0.7, label='1:1')
        rmse, bias = float(np.sqrt(np.mean((y - x) ** 2))), float(np.mean(y - x))
        ax.text(0.03, 0.97, f'n={len(x)}\nRMSE={rmse:.3f}\nbias={bias:+.3f}', transform=ax.transAxes,
                va='top', ha='left', fontsize=7.5 * k, family='monospace')
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal', 'box')
        tk = np.arange(0, 1.0001, 0.2) if lim[1] == 1 else np.arange(0, 0.1001, 0.02)
        ax.set_xticks(tk); ax.set_yticks(tk)
        ax.tick_params(pad=3.5 * K[0] + 1)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(ttl, pad=4 * K[0] + 7)
        ax.legend(loc='lower right', frameon=False)
    cb = plt.colorbar(hb, cax=cax); cb.set_label('pair density')


def letter(ax, s, k, dx=-0.02, dy=1.02):
    ax.text(dx, dy, f'({s})', transform=ax.transAxes, fontsize=9 * k,
            fontweight='bold', va='bottom', ha='right')


# ---------------------------------------------------------------- S1-S13 (original 10.5 x 7.2 in)
def si_figure(p, heading, out, k, L=dict(), save=True):
    style(k)
    L = {**dict(hspace=0.38, wspace=0.28, left=0.07, right=0.93, top=0.90, bottom=0.08, H=7.2, sup=0.975), **L}
    fig = plt.figure(figsize=(10.5, L['H']))
    if 'gA' in L:      # explicit spacer columns (wider gap before the joint-exceedance panel)
        wr = [1, L['gA'], 1, L['gB'], 1, L['gcb'], 0.05]
        gs = GridSpec(2, 7, figure=fig, width_ratios=wr, hspace=L['hspace'], wspace=0,
                      left=L['left'], right=L['right'], top=L['top'], bottom=L['bottom'])
        cols, cbc = (0, 2, 4), 6
    else:
        gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.05], hspace=L['hspace'], wspace=L['wspace'],
                      left=L['left'], right=L['right'], top=L['top'], bottom=L['bottom'])
        cols, cbc = (0, 1, 2), 3
    top = [fig.add_subplot(gs[0, c]) for c in cols]
    bot = [fig.add_subplot(gs[1, c]) for c in cols]
    heatmaps(top, fig.add_subplot(gs[0, cbc]), p)
    scatters(bot, fig.add_subplot(gs[1, cbc]), p, k)
    fig.suptitle(heading, fontsize=11 * k, y=L['sup'])
    return finish(fig, out, save, scale=PAGE_W / 10.5)


# ---------------------------------------------------------------- Figure 5 (original 17 x 9.6 in)
def figure5(out, k, L=dict(), save=True):
    style(k)
    L = {**dict(H=9.6, hr=[1, 1, 1.05], hspace=0.72, left=0.05, right=0.96, top=0.92, bottom=0.07,
                ws=0.35, gapw=0.45, head=0.06, ldx=-0.02, mleft=0.12), **L}
    d = pd.read_csv(DATA / 'fig05_spatial_coherence_MRI.csv')
    fig = plt.figure(figsize=(17.0, L['H']))
    outer = GridSpec(3, 1, figure=fig, height_ratios=L['hr'], hspace=L['hspace'],
                     left=L['left'], right=L['right'], top=L['top'], bottom=L['bottom'])
    letters = iter('ABCDEFGHIJKL')
    for r, (panels, heading) in enumerate([('A-F', 'MRI historical (2008-2014)'), ('G-L', 'MRI future (2070-2099)')]):
        p = d[d['panels'] == panels]
        # explicit spacer columns: (heatmap gaps) (block gap) (scatter gaps, wider before F/L)
        g1, g2, g3, g4 = L['g_hm'], L['gapw'], L['g_sc'], L['g_sc2']
        wr = [1, g1, 1, g1, 1, L['g_cb'], 0.05, g2, 1, g3, 1, g4, 1, L['g_cb'], 0.05]
        gs = outer[r].subgridspec(1, len(wr), width_ratios=wr, wspace=0)
        hm = [fig.add_subplot(gs[0, c]) for c in (0, 2, 4)]
        sc = [fig.add_subplot(gs[0, c]) for c in (8, 10, 12)]
        heatmaps(hm, fig.add_subplot(gs[0, 6]), p)
        scatters(sc, fig.add_subplot(gs[0, 14]), p, k)
        for ax in hm:
            letter(ax, next(letters), k, L['hdx'], L['hdy'])
        for ax in sc:
            letter(ax, next(letters), k, L['ldx'], L['ldy'])
        y = outer[r].get_position(fig).y1
        fig.text(0.5, y + L['head'], heading, ha='center', fontsize=11 * k, fontweight='bold')
    m = d[d['panels'] == 'M']
    gs = outer[2].subgridspec(1, 3, width_ratios=[L['mleft'], 1, L.get('mright', 0.12)])
    ax = fig.add_subplot(gs[0, 1])
    labels = [c.replace(' historical 2008-2014', '\nPast').replace(' future 2070-2099', '\nFuture')
              for c in m['configuration']]
    obs, med, samp = (m['excess_joint_adcirc'].to_numpy(), m['excess_joint_ensemble_median'].to_numpy(),
                      m['excess_joint_per_sample_mean'].to_numpy())
    x = np.arange(len(labels)); w = 0.27
    ax.bar(x - w, obs, w, label=ADCIRC_LABEL, color='#2b8cbe', edgecolor='white', lw=0.5)
    ax.bar(x, med, w, label='Ensemble median', color='#FDBD6F', edgecolor='white', lw=0.5)
    ax.bar(x + w, samp, w, label='Per-sample mean', color='#D32C27', edgecolor='white', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('Mean pairwise dependence\n(excess joint prob above independence)')
    ax.set_title('Cross-gauge dependence across GCMs and splits', pad=6)
    ax.grid(axis='y', alpha=0.3, ls=':'); ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    ax.set_ylim(0, max(obs.max(), med.max(), samp.max()) * L.get('ytop', 1.18))
    letter(ax, 'M', k, L['mdx'], 1.02)
    return finish(fig, out, save, scale=PAGE_W / 17.0)


# ---------------------------------------------------------------- checks
def _texts(fig):
    """Texts that are actually drawn (tick labels outside the view limits are skipped)."""
    drawn_ticks = set()
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis._update_ticks():
                drawn_ticks.add(id(t.label1)); drawn_ticks.add(id(t.label2))
    out = []
    for t in fig.findobj(plt.Text):
        if not (t.get_visible() and t.get_text().strip()):
            continue
        if t.get_figure(root=True) is not fig:
            continue
        is_tick = any(t is tk.label1 or t is tk.label2 for ax in fig.get_axes()
                      for axis in (ax.xaxis, ax.yaxis) for tk in axis.get_major_ticks())
        if is_tick and id(t) not in drawn_ticks:
            continue
        if is_tick and not t.get_visible():
            continue
        out.append(t)
    return out


def overlaps(fig, report=False):
    """Overlap area (px^2) of: text with other text, text with axes it does not belong
    to, in-axes text/legends with plotted data (hexbin cells, bars), text outside figure."""
    from matplotlib.collections import PolyCollection
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    tb = [(t, t.get_window_extent(r)) for t in _texts(fig)]
    axes = fig.get_axes()
    W, H = fig.bbox.width, fig.bbox.height
    q = 0.01 * fig.get_figwidth() / PAGE_W * fig.dpi / 2       # 0.01 in minimum clearance at print size
    def inter(a, b):
        return max(0, min(a.x1, b.x1) - max(a.x0, b.x0) + 2 * q) * max(0, min(a.y1, b.y1) - max(a.y0, b.y0) + 2 * q)
    bad = 0.0; log = []
    for k, (t, b) in enumerate(tb):
        e = max(0, -b.x0) * b.height + max(0, b.x1 - W) * b.height + max(0, -b.y0) * b.width + max(0, b.y1 - H) * b.width
        if e: log.append(('outside', t.get_text()[:30], e)); bad += e
        for t2, b2 in tb[k + 1:]:
            e = inter(b, b2)
            if e: log.append(('text-text', t.get_text()[:30], t2.get_text()[:30], e)); bad += e
        for a in axes:
            if a is t.axes:
                continue
            e = inter(b, a.get_window_extent(r))
            if e: log.append(('text-axes', t.get_text()[:30], e)); bad += e
    # in-axes text vs data
    for a in axes:
        inner = list(a.texts) + (list(a.get_legend().get_texts()) if a.get_legend() else [])
        if a.get_legend():
            inner.append(a.get_legend())
        for t in inner:
            b = t.get_window_extent(r)
            for c in a.collections:
                if isinstance(c, PolyCollection) and c.get_offsets().size:
                    xy = a.transData.transform(c.get_offsets())
                    inside = (xy[:, 0] > b.x0 - 3) & (xy[:, 0] < b.x1 + 3) & (xy[:, 1] > b.y0 - 3) & (xy[:, 1] < b.y1 + 3)
                    if inside.any(): log.append(('text-data', getattr(t, 'get_text', lambda: 'legend')()[:30], int(inside.sum()))); bad += 50 * inside.sum()
            for p in a.patches:
                e = inter(b, p.get_window_extent(r))
                if e: log.append(('text-bar', getattr(t, 'get_text', lambda: 'legend')()[:30], e)); bad += e
    if report:
        for l in log[:15]: print('   ', l)
    return bad


def finish(fig, out, save, report=False, scale=1.0):
    bad = overlaps(fig, report)
    if save:
        fig.savefig(OUT / out, dpi=DPI * scale)
    plt.close(fig)
    return bad


# (data file, figure heading)
SI = [('figS01_spatial_coherence_NCEP.csv', 'NCEP/NCAR reanalysis (2011-2014)')]
for g in ['AWI', 'BCC', 'CNRM', 'IPSL', 'MIROC', 'MPI']:
    for tag, word, yrs in [('PAST', 'historical', '2008-2014'), ('FUTURE', 'future', '2070-2099')]:
        SI.append((f'figS{len(SI) + 1:02d}_spatial_coherence_{g}_{tag}.csv', f'{g} {word} ({yrs})'))
