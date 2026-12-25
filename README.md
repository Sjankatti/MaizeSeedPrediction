# KernelSage: code and results

Data: `git clone https://github.com/PritamPrajarpathi/Corn-Seed-Analysis corn` (commit a9ada96). The images are not included here; check their licence before reuse.

Run from the parent folder, with `out/` as the output folder:

1. `python3 code/prep.py corn/dataset/Test out` – read images, handcrafted features
2. `python3 code/feats.py out` – encoder features (weights are downloaded to `w/`)
3. `python3 code/exp.py out` – main results, ablation, leakage, conformal sets
4. `python3 code/robust.py out`, `context.py`, `iso.py`, `shift.py`, `ft.py` – audit, robustness, isolated kernels, unseen kernels, end-to-end training
5. `python3 code/gen.py out`; `python3 code/pix.py out 40`; `python3 code/pixeval.py out` – generative models
6. `python3 code/lots.py out`; `python3 code/plan.py out` – lot simulation and sample size
7. `python3 code/llm.py out` – scores the LLM answers in `results/llm_pred.json` (object indices: `llm_idx.npy`)
8. `python3 code/reports.py out make`, then `check` – lot records and verifier

Steps 3 to 8 read files written by earlier steps. `results/` holds the outputs used in the paper. The scripts in `manuscript/` contain absolute paths that must be adapted.
Packages: torch, timm, torchvision, scikit-learn, scipy, opencv-python, pandas, matplotlib, joblib.
Pixel diffusion is limited by time (40 minutes), so the number of updates depends on the machine.
