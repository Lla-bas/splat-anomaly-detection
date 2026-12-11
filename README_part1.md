# Part 1: Reproducing SplatPose

How to run the first mandatory part of the project (project PDF, p.5) on Google Colab:
the official SplatPose code on one MAD-Sim class at a time, for our four classes
(`02Unicorn`, `03Mallard`, `07Owl`, `16Cat`) and for the ablations.

## One-time setup (per person)

1. **Shortcut to the shared folder.** In Google Drive: *Shared with me* → right-click the `SplatPose` folder →
   *Organize → Add shortcut → My Drive*. Keep the name `SplatPose`.
2. **Your copy of the notebook.** Open `notebooks/part1_template.ipynb` in Colab
   (*File → Open notebook → GitHub*, tick *Include private repos*), then *File → Save a copy in Drive*.
   Never edit the template itself.
3. **GPU.** *Runtime → Change runtime type → T4 GPU*.

## Where the SplatPose code comes from (cell 2)

- `USE_OUR_REPO = False` (current): the official SplatPose repo, pinned to `SPLATPOSE_COMMIT`.
- `USE_OUR_REPO = True` (after the pioneer has run the notebook's Appendix once): our private repo,
  which contains SplatPose in `splatpose/` with our changes. Needs a GitHub token saved in Colab *Secrets* as `GH_TOKEN`.
  Data, checkpoints (`PAD_utils/` models) and results never go into git: they stay on Drive.

## Every session

1. Run cells **1–5** from the top (5–10 min). They mount Drive, unzip the data, download SplatPose,
   install packages with the compatibility fixes, compile the CUDA extensions and restore the prepared data.
2. In cell **6** set `CLASS`, `PREFIX` and, for ablations, `EXTRA`. Run it.
3. When it finishes, run cell **8** and copy the metrics into the shared results table.

One class per session. Keep the tab open: training (30k iterations) takes a while on a T4.

## What to set in cell 6

| Variable | Meaning | Examples |
|---|---|---|
| `CLASS` | MAD-Sim class | `02Unicorn`, `03Mallard`, `07Owl`, `16Cat` |
| `PREFIX` | Experiment name; results go to `outputs/runs/results_<PREFIX>_<SEED>/<CLASS>` | `default`, `k50`, `iters7k` |
| `EXTRA` | Extra flags | `-k 50` (pose refinement steps, default 175), `-gauss_iters 7000` (GS iterations, default 30000), `-train 0` (reuse a saved splat) |

For the pose-steps ablation, run `default` first, then reuse its splat with
`PREFIX = 'default'` and `EXTRA = '-train 0 -k 50'`: only pose estimation and detection rerun.
The training-views ablation has no flag yet (to be added).

## Where things are on Drive (`SplatPose/`)

| Path | Content |
|---|---|
| `data/MAD-Sim.zip` | Original dataset |
| `data/MAD-Sim_3dgs.zip` | Dataset converted by `prepare_lego_ad.py` |
| `data/PAD_utils_model.zip` | Retrieval models for the coarse pose step |
| `outputs/runs/results_<PREFIX>_<SEED>/<CLASS>/` | Trained splat and outputs of a run |
| `outputs/runs/results_<PREFIX>_<SEED>/<CLASS>_log.txt` | Full console log, including the metrics |

## If Colab disconnects

Run cells 1–5 again, then cell 7.
- If it shows a saved splat: set `EXTRA = '-train 0'` in cell 6 and run it (only evaluation is repeated).
- If not: run cell 6 again normally.

## Known issues already fixed in the notebook

SplatPose pins 2022–2023 package versions that do not install on Colab's Python 3.13. The notebook installs them
without pins and patches three lines of the code: `#include <cstdint>` in the rasterizer header,
`kornia.utils.grid` → `kornia.utils`, and `np.byte` → `np.uint8`. If a new error appears,
fix it in the template (one line in cell 3) and commit it, so everyone gets the fix.

## Reference results (project PDF, Table 1)

| Class | Image AUROC | Pixel AUROC |
|---|---|---|
| Unicorn | 97.9 | 99.6 |
| Mallard | 97.4 | 99.7 |
| Owl | 86.8 | 99.2 |
| Cat | 82.4 | 99.3 |
