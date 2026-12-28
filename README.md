# EE 58009 term project – code package

Reproduction of Zhu et al., *Enhancing CNN-based channel estimation using transfer learning in OFDM systems* (SPAWC 2023), Fig. 5(a), and extension to ray-traced Munich channels (Sionna RT).

## Files
| File | Purpose |
|---|---|
| `EE58009_Fig5a_Reproduction.ipynb` | reproduction (cells 1-15; 14b, 14c, 14d are the diagnostics of Table IV-VI of the report) |
| `EE58009_Extension_Munich.ipynb` | extension (dataset generation, E1-E4, hypothesis tests; optional cell 12b) |
| `make_figures.py` | regenerates Figs. 1, 2 and 4-9 of the report from the two result files (output names: fig0_pipeline = Fig. 1, fig1_repro = 2, fig3_e1 = 4, fig4_e2snr = 5, fig5_e2eff = 6, fig6_e3 = 7, fig7_e4 = 8, fig8_e4snr = 9) |
| `repro_fig5a_results.npz` | reproduction results (written by reproduction cell 15) |
| `results.npz`, `hp.json`, `meta.json` | extension results, selected hyper-parameters, dataset settings (written to `ee58009_ckpt/munich/` on Drive) |

## How to run (Google Colab, T4 GPU)
1. **Reproduction.** Upload `EE58009_Fig5a_Reproduction.ipynb`, select a T4 GPU, run all cells in order (`QUICK = False`, `N_SEEDS = 5`). Cell 13 saves each finished seed to Drive (`ee58009_ckpt`); after a disconnect rerun cells 1-10, run `ctu_models = {}`, then cell 13. About 15-30 min.
2. **Extension.** Upload `EE58009_Extension_Munich.ipynb` to a new Colab notebook with a T4 GPU, run cell 1 (installs `sionna-rt==2.2.1`), then all cells in order. It loads `ctu_seed0..4.pt` from `ee58009_ckpt` and trains seeds 5-9 on first use. Everything long is cached on Drive (`ee58009_ckpt/munich/`), so reruns skip finished stages. Set `QUICK = True` first for a smoke test.
3. **Figures.** `python make_figures.py results.npz repro_fig5a_results.npz figs/` writes Figs. 1, 2 and 4-9. Fig. 3 (dataset) is produced by cell 7 of the extension notebook.

## Seeds
* Reproduction, seed `s` in 0..4: PyTorch seed `s` (CTU model), `500+s` (ETU model); data seeds `1000+s` (CTU), `2000+s` (ETU), `3000+s` (TL); test sets 999 (ETU) and 998 (CTU); classical baselines use test seeds `10+s`; RBF tuning uses seed 123.
* Extension: dataset chunk `c` uses seed `10000+c`; block split seed 2024; seed `s` sets the scratch initialisation (`900+s`), the fine-tuned model (pretrained model `s`), the sample subset (`7000+13*s+N`), the training noise (`8000+s+N`) and the mini-batch order (`s`); test noise `100000+SNR`; validation noise 555. Seeds 0-4 (0-9 at N = 100); hyper-parameters are selected with seed 0.

## Software
Python 3.13, PyTorch 2.14.1, NumPy 2.4, Sionna RT 2.2.1 (Mitsuba CUDA variant), NVIDIA Tesla T4.

## Notes
* The channel tables are CTU = 3GPP TR 25.943 Table 5.2 (20 taps) and ETU = 3GPP TS 36.101 Annex B (9 taps).
* AI assistance (Claude) was used for the code and the report draft; see Appendix A of the report.
