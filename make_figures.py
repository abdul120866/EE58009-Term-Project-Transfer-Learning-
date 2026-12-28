"""Regenerates every result figure of the report from the saved result files.
usage: python make_figures.py results.npz repro_fig5a_results.npz [outdir]
(results.npz: extension notebook, Drive folder ee58009_ckpt/munich/ ; repro_fig5a_results.npz: reproduction notebook, cell 15)"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t as student_t
ext = dict(np.load(sys.argv[1])); rep = dict(np.load(sys.argv[2])); out = sys.argv[3] if len(sys.argv) > 3 else "."
os.makedirs(out, exist_ok=True)
S = np.arange(0, 41, 5); ix = lambda s: list(S).index(s); NL = [100, 500, 1000, 3000]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "legend.fontsize": 5.8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "lines.linewidth": 1.0, "lines.markersize": 3.2, "figure.dpi": 100})
def ci(a):
    n = a.shape[0]; return student_t.ppf(0.975, n-1)*a.std(0, ddof=1)/np.sqrt(n) if n > 1 else 0*a.mean(0)
C = {"zs": dict(color="0.45", ls="--", marker="x"), "ref": dict(color="k", ls=":", marker="s"), "amm": dict(color="tab:cyan", marker="^"),
     "scratch": dict(color="tab:green", marker="d"), "ft": dict(color="tab:purple", marker="*"), "last": dict(color="tab:orange", marker="o"),
     "last2": dict(color="tab:brown", marker="v"), "lin": dict(color="tab:orange", marker="o"), "rbf": dict(color="tab:blue", marker="v", ls="--"),
     "mmse": dict(color="tab:red", marker="s"), "ctu": dict(color="tab:red", marker="o"), "etu": dict(color="tab:green", marker="d"),
     "tl": dict(color="tab:purple", marker="*"), "mmse_o": dict(color="k", marker="s"), "rbf_t": dict(color="tab:cyan", marker="^")}
def curve(ax, a, label, st, x=S): ax.errorbar(x, a.mean(0), yerr=ci(a), capsize=1.5, elinewidth=0.6, label=label, **st)
def finish(ax, xl="SNR [dB]", yl="NMSE", grid=True): ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(alpha=0.3, which="both", lw=0.4)


def shared_legend(fig, ax0, ncol=3, bottom=0.2):
    h, l = ax0.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, handlelength=1.8, columnspacing=1.0)
    fig.tight_layout(pad=0.4, rect=[0, bottom, 1, 1])

# Fig 1: reproduction
fig, ax = plt.subplots(figsize=(3.45, 2.55)); rs = rep["snrs"]
for k, lab, st in [("classical_mmse", "LS+MMSE (oracle)", C["mmse_o"]), ("classical_rbf_fixed", "LS+RBF, fixed width (CNN input)", C["rbf"]), ("classical_rbf", "LS+RBF, tuned per SNR", C["rbf_t"]),
                   ("cnn_ctu", "SRCNN CTU (mismatched)", C["ctu"]), ("cnn_etu", "SRCNN ETU (matched)", C["etu"]), ("cnn_tl", "SRCNN TL (CTU→ETU)", C["tl"])]:
    curve(ax, rep[k], lab, st, rs)
ax.axvline(35, color="gray", ls=":", lw=0.7); finish(ax, yl="MSE"); ax.legend(loc="lower left"); fig.tight_layout(pad=0.4); fig.savefig(f"{out}/fig1_repro.png", dpi=300); plt.close(fig)

# Fig 3: E1
fig, ax = plt.subplots(figsize=(3.45, 2.45))
ax.semilogy(S, ext["lin"][0], label="LS + linear", **C["lin"]); ax.semilogy(S, ext["rbf"][0], label="LS + RBF (CNN input)", **C["rbf"])
ax.semilogy(S, ext["mmse_full"][0], label="MMSE, covariance from full pool", **C["mmse"])
curve(ax, ext["zs"][:5], "SRCNN CTU, zero-shot", C["zs"]); curve(ax, ext["ref"], "SRCNN scratch, full pool", C["ref"])
finish(ax); ax.legend(); fig.tight_layout(pad=0.4); fig.savefig(f"{out}/fig3_e1.png", dpi=300); plt.close(fig)

# Fig 4: E2 vs SNR for N = 100 and 3000
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.55), sharey=True)
for ax, N in zip(axs, (100, 3000)):
    n = ext[f"ft__all__{N}"].shape[0]; curve(ax, ext["zs"][:n], "zero-shot", C["zs"]); ax.semilogy(S, ext["ref"].mean(0), label="scratch, full pool", **C["ref"])
    curve(ax, ext[f"amm__-__{N}"], "adaptive MMSE", C["amm"]); curve(ax, ext[f"scratch__all__{N}"], "scratch", C["scratch"]); curve(ax, ext[f"ft__all__{N}"], "fine-tuned", C["ft"])
    finish(ax, yl="NMSE" if N == 100 else ""); ax.set_title(f"N = {N}")
shared_legend(fig, axs[0], 3, 0.24); fig.savefig(f"{out}/fig4_e2snr.png", dpi=300); plt.close(fig)

# Fig 5: data efficiency at 20 / 30 dB ; Fig 6: layers tuned
for name, items, title in [("fig5_e2eff", [("amm__-", "adaptive MMSE", C["amm"]), ("scratch__all", "scratch", C["scratch"]), ("ft__all", "FT, all layers", C["ft"])], "E2"),
                           ("fig6_e3", [("scratch__all", "scratch", C["scratch"]), ("ft__last", "FT, last layer", C["last"]), ("ft__last2", "FT, last two", C["last2"]), ("ft__all", "FT, all layers", C["ft"])], "E3")]:
    fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.55))
    for ax, s in zip(axs, (20, 30)):
        for k, lab, st in items:
            A = [ext[f"{k}__{N}"][:, ix(s)] for N in NL]
            ax.errorbar(NL, [a.mean() for a in A], yerr=[ci(a[:, None])[0] for a in A], capsize=1.5, elinewidth=0.6, label=lab, **{kk: v for kk, v in st.items() if kk != "ls"})
        ax.axhline(ext["zs"][:5, ix(s)].mean(), color="0.45", ls="--", lw=0.8, label="zero-shot"); ax.axhline(ext["ref"][:, ix(s)].mean(), color="k", ls=":", lw=0.8, label="scratch, full pool")
        ax.set_xscale("log"); finish(ax, xl="fine-tuning samples N", yl=f"NMSE at {s} dB" if s == 20 else f"NMSE at {s} dB")
    shared_legend(fig, axs[0], 3, 0.25); fig.savefig(f"{out}/{name}.png", dpi=300); plt.close(fig)

# Fig 7: mobility
fig, axs = plt.subplots(1, 2, figsize=(3.45, 2.45)); sp = ["10 Hz", "96 Hz", "300 Hz"]; xs = [10, 96, 300]
for ax, s in zip(axs, (20, 30)):
    for m_, lab, st in [("zs", "zero-shot", C["zs"]), ("amm", "adaptive MMSE", C["amm"]), ("scratch", "scratch", C["scratch"]), ("ft", "fine-tuned", C["ft"])]:
        A = [ext[f"mob__{p}__{m_}"][:, ix(s)] for p in sp]
        ax.errorbar(xs, [a.mean() for a in A], yerr=[ci(a[:, None])[0] for a in A], capsize=1.5, elinewidth=0.6, label=lab, **st)
    ax.set_xscale("log"); finish(ax, xl="max. Doppler [Hz]", yl=f"NMSE at {s} dB"); ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
shared_legend(fig, axs[0], 4, 0.14); fig.savefig(f"{out}/fig7_e4.png", dpi=300); plt.close(fig)
print("figures written to", out)

# ---- Fig 0: pipeline and fine-tuning scopes (diagram, no data needed) ----
from matplotlib.patches import Rectangle
def box(ax, x, y, w, h, text, fc="white", ec="k", fs=5.4, lw=0.7):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw)); ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs)
def arrow(ax, x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=0.7))
fig, ax = plt.subplots(figsize=(3.45, 2.3)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.00, 0.70, 0.15, 0.22, "48 LS\npilot\nvalues"); box(ax, 0.20, 0.70, 0.17, 0.22, "Gaussian\nRBF\ninterp.")
ax.add_patch(Rectangle((0.42, 0.64), 0.43, 0.34, fc="none", ec="k", lw=0.7)); ax.text(0.635, 0.945, "SRCNN, 14,114 parameters", ha="center", fontsize=5.2)
for x, t in [(0.435, "conv\n9×9, 64"), (0.575, "conv\n1×1, 32"), (0.715, "conv\n5×5, 2")]: box(ax, x, 0.68, 0.125, 0.20, t, fc="#e8e8f5", fs=4.8)
box(ax, 0.90, 0.70, 0.10, 0.22, "Ĥ\n72×14")
for x0, x1 in [(0.15, 0.20), (0.37, 0.42), (0.85, 0.90)]: arrow(ax, x0, 0.81, x1, 0.81)
ax.text(0.0, 0.545, "Fine-tuning scopes (blue = updated, grey = frozen); parameters per layer:", fontsize=5.3, ha="left")
for row, (lab, tr) in enumerate([("all layers", (1, 1, 1)), ("last two layers", (0, 1, 1)), ("last layer", (0, 0, 1))]):
    y = 0.36 - 0.18*row
    ax.text(0.0, y + 0.065, lab, fontsize=5.3, va="center")
    for x, t, f in [(0.30, "conv1  10,432", tr[0]), (0.52, "conv2  2,080", tr[1]), (0.74, "conv3  1,602", tr[2])]:
        box(ax, x, y, 0.21, 0.13, t, fc="#9ec5fe" if f else "#d9d9d9", fs=4.8)
fig.tight_layout(pad=0.3); fig.savefig(f"{out}/fig0_pipeline.png", dpi=300); plt.close(fig)

# ---- Fig 8: mobility, NMSE vs SNR for each speed ----
fig, axs = plt.subplots(2, 2, figsize=(3.45, 3.3)); axs = axs.ravel()
for ax, p in zip(axs[:3], ["10 Hz", "96 Hz", "300 Hz"]):
    for m_, lab, st in [("zs", "zero-shot", C["zs"]), ("amm", "adaptive MMSE", C["amm"]), ("scratch", "scratch", C["scratch"]), ("ft", "fine-tuned", C["ft"])]:
        curve(ax, ext[f"mob__{p}__{m_}"], lab, st)
    finish(ax); ax.set_title(f"{p}, N = 500")
h, l = axs[0].get_legend_handles_labels(); axs[3].axis("off"); axs[3].legend(h, l, loc="center", frameon=False, handlelength=2.0)
fig.tight_layout(pad=0.4); fig.savefig(f"{out}/fig8_e4snr.png", dpi=300); plt.close(fig)
print("extra figures written")
