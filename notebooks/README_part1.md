# Part 1: Reproducing SplatPose

How to run the first mandatory part of the project (project PDF, p.5) on Google Colab:
the official SplatPose code on one MAD-Sim class at a time, for our four classes
(`02Unicorn`, `03Mallard`, `07Owl`, `16Cat`) and for the ablations.

## One-time setup (per person)

1. **Shortcut to the shared folder.** In Google Drive: *Shared with me* → right-click the `SplatPose` folder →
   *Organize → Add shortcut → My Drive*. Keep the name `SplatPose`.
2. **Your copy of the notebook.** Open `notebooks/part1_template.ipynb` in Colab
   (*File → Open notebook → GitHub*, paste the repo URL), then *File → Save a copy in Drive*.
   Never edit the template itself.
3. **GPU.** *Runtime → Change runtime type → T4 GPU*.

## Where the code comes from (cell 2)

Our public repo contains SplatPose in `splatpose/` with our changes; Colab clones it without any token.
Changes to SplatPose are made in the repo (on a branch, through a pull request), never only in Colab.
Data, checkpoints and results never go into git: they stay on Drive.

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

## Changes to the original SplatPose code

Compared with the official repo (m-kruse98/SplatPose, commit `2c07b6d`). Changes 1–3 and 7 make the code run on
Colab's newer packages, 4 fixes the poses in our workflow, 5–6 make long runs resumable.
The notebook also installs the packages without the old version pins and links MAD-Sim into `splatpose/MAD-Sim`.

### 1. Rasterizer header
**File:** `submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h`

Previous code:
```cpp
#include <cuda_runtime_api.h>
```
New code:
```cpp
#include <cuda_runtime_api.h>
#include <cstdint>
```
**Why:** newer compilers no longer include the fixed-size integer types automatically.
**What it does:** defines types such as `uint32_t`, so the CUDA extension compiles. Rendering is unchanged.

### 2. kornia import
**File:** `PAD_utils/utils/fine_matching.py`

Previous code:
```python
from kornia.utils.grid import create_meshgrid
```
New code:
```python
from kornia.utils import create_meshgrid
```
**Why:** the module `kornia.utils.grid` no longer exists in recent kornia versions.
**What it does:** imports the same function, used by LoFTR (the image matcher of the coarse pose step).

### 3. Image data type
**File:** `gaussian_splatting/scene/dataset_readers.py`

Previous code:
```python
image = Image.fromarray(np.array(arr*255.0, dtype=np.byte), "RGB")
```
New code:
```python
image = Image.fromarray(np.array(arr*255.0, dtype=np.uint8), "RGB")
```
**Why:** `np.byte` is signed (-128 to 127) and recent Pillow versions reject it for RGB images.
**What it does:** stores pixels as unsigned 0–255 values when loading the training views.

### 4. Pairing training images with their poses
**File:** `pose_estimation.py`, `main_pose_estimation`

Previous code:
```python
train_poses = np.concatenate([np.array(a["transform_matrix"])[None,...] for a in trainset.camera_transforms["frames"]])
```
New code:
```python
name = lambda p: int(os.path.splitext(os.path.basename(p))[0])
pose_by_name = {name(f["file_path"]): f["transform_matrix"] for f in trainset.camera_transforms["frames"]}
train_poses = np.stack([np.array(pose_by_name[name(p)]) for p in trainset.images])
```
**Why:** the original pairs images and poses by position. This is correct after `prepare_lego_ad.py` renames the files
to `000.png`, `001.png`, ... Our notebook restores the prepared data from Drive and unzips the raw MAD-Sim, whose names
(`0.png`, `1.png`, `10.png`, ...) sort in a different order, so almost every image got the pose of another view.
**What it does:** looks up each pose by file name. Unicorn went from 46.3 to 97.5 image AUROC and from 85.7 to 99.6
pixel AUROC.

### 5. Loading the splat
**File:** `pose_estimation.py`, `main_pose_estimation`

Previous code (inside the loop, for every test image):
```python
gaussians.load_ply(os.path.join(model_dir, "point_cloud", "iteration_" + str(30000), "point_cloud.ply"))
```
New code:
```python
# once, before the loop
pc_dir = os.path.join(model_dir, "point_cloud")
last_iter = max(int(d.split("_")[-1]) for d in os.listdir(pc_dir))
ply_path = f"/tmp/{cur_class}_point_cloud.ply"
shutil.copy(os.path.join(pc_dir, f"iteration_{last_iter}", "point_cloud.ply"), ply_path)

# inside the loop
gaussians.load_ply(ply_path)
```
**Why:** iteration 30000 was hard-coded, so runs with another `-gauss_iters` would fail. The file was also read from
Drive for every test image.
**What it does:** finds the last saved iteration and copies the splat once to the local disk.

### 6. Resumable pose estimation
**File:** `pose_estimation.py`, `main_pose_estimation` (also adds `import shutil, torchvision`)

Previous code: none. Results were kept only in memory until the last image.

New code:
```python
# before the loop
cache_dir = os.path.join(model_dir_location, f"pose_cache_k{k}")
os.makedirs(cache_dir, exist_ok=True)

# start of each iteration: skip images already done
ref_png = os.path.join(cache_dir, filename)
meta_pt = ref_png.replace(".png", ".pt")
if os.path.exists(meta_pt):
    normal_images.append(set_entry[0].cpu())
    reference_images.append(torchvision.io.read_image(ref_png).float() / 255)
    times.append(torch.load(meta_pt, weights_only=False)["time"])
    continue

# end of each iteration: save the result
torchvision.utils.save_image(reference_images[-1], ref_png)
torch.save({"time": times[-1], "c2w_init": c2w_init.cpu(), "cam_transf": cam_transf.state_dict()}, meta_pt)
```
**Why:** pose estimation takes about 2 hours per class, and a Colab disconnection lost all of it.
**What it does:** saves the reference rendering and the estimated pose of each test image on Drive, and skips finished
images on restart. Cached references are 8-bit PNGs, so metrics may differ very slightly after a resume.
**Note:** the cache depends only on `k`. Use a new `PREFIX` whenever the splat is retrained with other settings.

### 7. Binary ground-truth masks
**File:** `train_and_render.py`

Previous code:
```python
gt_mask = np.concatenate([np.asarray(tf_mask(a))[None,...] for a in gt_masks], axis=0)
```
New code:
```python
gt_mask = np.concatenate([np.asarray(tf_mask(a))[None,...] for a in gt_masks], axis=0)
gt_mask = (gt_mask > 0).astype(np.uint8)
```
**Why:** masks contain 0 and 255, but recent scikit-learn versions require 0/1 labels.
**What it does:** converts the masks to 0 (normal) and 1 (defect) before computing pixel AUROC and AUPRO.

## Reference results (project PDF, Table 1)

| Class | Image AUROC | Pixel AUROC |
|---|---|---|
| Unicorn | 97.9 | 99.6 |
| Mallard | 97.4 | 99.7 |
| Owl | 86.8 | 99.2 |
| Cat | 82.4 | 99.3 |
