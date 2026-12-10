# SADER with AllClear

Download AllClear separately, then point SADER at your local data. There are no download scripts, standalone preparation utilities, or test modules in `sgm/data/allclear`.

## Dataset class

`sgm/data/allclear/allclear.py` contains a single `AllClear(Dataset)` class. Like `Sen2_MTC_New_Multi`, it uses PyTorch's `Dataset`, indexes `filepair` and `image_name`, reads images in `image_read`, and implements `__getitem__` and `__len__`. It does not inherit from `Sen2_MTC_New_Multi`: that class assumes another folder layout and four-band images. AllClear uses 13-band GeoTIFFs and its own JSON format.

The class returns SADER's existing `target`, `S2`, `dates`, and `image_path` fields. When enabled, it also returns input `masks`, `coverage`, and `target_mask`. `sample_id` identifies the AllClear sample for prediction TIFF export. It reuses SADER's original `process_MS` and `read_img` helpers, shared with the Sentinel loader. Image and mask reading share one `image_read` method. Manifest entries with the wrong number of frames, duplicate inputs, target/input overlap, missing images, or missing required masks are skipped with ordinary conditions. The loader prints the retained sample count for each manifest. With a partial download, evaluation therefore covers only retained samples, not the full official test set. If a split retains zero samples, download the missing data for that split or supply a matching manifest; do not reuse training samples as validation/test data. There are no explicit exception statements or exception handlers in the class; file-reading errors are left to the underlying libraries. The original diffusion engine, temporal UNet, conditioner, denoiser, loss, EMA, scheduler, and training entry point remain in use.

## Setup

Copy the modified SADER code to your Colab/Kaggle workspace, and use your separately downloaded data. The notebook `allclear_colab_kaggle.ipynb` contains editable Colab/Kaggle paths, a GPU smoke test, live epoch/batch progress, checkpoint selection, epoch plots, and testing after training. It does not download data.

From SADER, install:

```bash
python -m pip install -r requirements-allclear.txt
```

Use a GPU runtime with matching CUDA PyTorch/torchvision builds (PyTorch >=2.4; Python 3.10-3.12 recommended). Restart the notebook kernel after installing dependencies if needed. The focused requirements file avoids the malformed lines in the upstream environment dump. NATTEN, FlashAttention, xformers, and the MAE submodule are not required by this configuration.

## Data paths

Edit the `allclear` section in `configs/example_training/allclear.yaml`:

| Setting | Use |
| --- | --- |
| `train_root` | Folder directly containing training `roi*` directories |
| `test_root` | Folder directly containing test `roi*` directories |
| `train_manifest` | Optional training sample JSON; null indexes raw folders |
| `val_manifest` | Optional validation sample JSON; null indexes raw folders |
| `test_manifest` | Required test sample JSON |

In the provided workspace the roots are `../data_train` and `../data_test/allclear_dataset`. On Colab replace them with your downloaded locations, for example `/content/data_train` and `/content/data_test/allclear_dataset`. On Kaggle, use your attached dataset paths under `/kaggle/input` and a writable log directory under `/kaggle/working`.

Raw image paths have this form:

```text
DATA_ROOT/roi1001064/2022_10/s2_toa/roi1001064_s2_toa_2022_10_11_median.tif
DATA_ROOT/roi1001064/2022_10/cld_shdw/roi1001064_cld_shdw_2022_10_11_median.tif
```

With null training/validation manifests, `AllClear.get_paths` indexes these folders during dataset initialization. It deterministically holds out 10% of ROIs using seed 23. Both dataset configurations must use the same root, seed, and `val_fraction` to preserve the holdout. At least two ROI folders are required. Each completely clear target is paired with the nearest three distinct observations within 30 days, ordered by capture date. The target is excluded from the inputs. No generated JSON or preparation command is needed. Folder indexing reads masks and can take time on larger subsets.

If you already have official training/validation sample JSONs, set both manifest paths. The dataset uses those samples directly instead of generating a local ROI split. Official JSON keys `s2_toa` and `target` are supported; old absolute image paths are relocated from their `roi...` suffix. Both JSONs must use images available under `train_root`; split membership comes from the supplied JSONs. Test always uses an explicit sample JSON, avoiding accidental reuse of raw training observations for testing.

Raw indexing is a local sampling policy, not the official AllClear benchmark sample protocol. Options in `data.params.train.params` and the validation equivalent include `val_fraction`, `seed`, `max_days`, `max_target_coverage`, and `multi_temporal`. Keep `multi_temporal: 3` for the provided network. The default `max_target_coverage: 0.0` ensures clear supervision for the unchanged SADER loss; increasing it allows contaminated target pixels into training. AllClear S1, Landsat, and Dynamic World files are not inputs to this optical configuration.

Images and masks use the same central 256x256 crop. The supplied training images already have that size; the supplied test images are 315x315. Reflectance uses SADER's clipping to [0,10000], normalization to [0,1], then scaling to [-1,1]. Input dates use SADER's 2014-04-03 epoch. Training flips are applied consistently to all input dates, targets, and masks, without the mutable read counter used by the Sen2 loader.

## Train

Run one real training/validation batch first:

```bash
python main.py --base configs/example_training/allclear.yaml --no-test true -l ./logs-smoke lightning.trainer.fast_dev_run=1
```

Then train:

```bash
python main.py --base configs/example_training/allclear.yaml --no-test true -l ./logs
```

Defaults: one GPU, batch size 1, two workers, 100 epochs, float32, gradient checkpointing, AdamW at 1e-4, and EMA. These are starting hyperparameters, not tuned AllClear results. Data setup initializes only the requested stage, so test files are not needed while training. For worker-related errors, try `data.params.num_workers=0`. Save logs to persistent storage if you need them after a Colab runtime ends.

Training shows a Lightning progress bar with epoch/batch counts, batch loss, learning rate, epoch-average `train_loss`/`val_loss`, and validation metrics. CSV metrics can be plotted using the notebook. Checkpoints are saved under `logs/RUN_NAME/checkpoints/`: `best-*.ckpt` is selected by validation RMSE, while `last.ckpt` resumes training. The notebook automatically selects the best checkpoint from its current run before testing. Resume your own trusted checkpoint with:

```bash
python main.py --base configs/example_training/allclear.yaml --no-test true --resume_from_checkpoint ./logs/RUN_NAME/checkpoints/last.ckpt -l ./logs-resumed
```

## Test and predict

For evaluation, prefer the saved `best-*.ckpt`; `last.ckpt` is also supported. The notebook selects it automatically and shows the final test metrics table.

Test a trained checkpoint:

```bash
python main.py --base configs/example_training/allclear.yaml -t false model.params.ckpt_path=./logs/RUN_NAME/checkpoints/last.ckpt -l ./test-logs
```

Export predictions with batch size 1:

```bash
python main.py --base configs/example_training/allclear.yaml -t false --no-test true --predict true model.params.ckpt_path=./logs/RUN_NAME/checkpoints/last.ckpt -l ./prediction-logs
```

The test folder provided here has no cloud/shadow masks, so test/predict `load_masks` defaults to false. Evaluation uses full-image SADER RMSE, MAE, PSNR, SAM, and SSIM. If you have matching `cld_shdw` files, enable `load_masks: true` to exclude cloudy/shadowed target pixels using mask bands 2 and 5. Missing masks are never silently treated as clear. Masked SSIM averages SADER's SSIM map over valid target pixels; it is not claimed to exactly reproduce the official AllClear evaluator. Do not compare masked and full-image scores as if their protocols were identical.

Predictions include RGB previews, normalized float32 13-band GeoTIFFs with the central-crop georeferencing, and per-image CSV metrics. Testing only initializes test data, so training manifests/data are not required for that command.

## Model initialization and validation

No pretrained weights are downloaded: `model.params.ckpt_path` is null for training, LPIPS is disabled, and the configuration uses SADER's existing Euler sampler. The MAE deterministic-resampling variant requires separate trained MAE weights and is not enabled. Set `model.params.ckpt_path` to your own checkpoint when testing.

The refactored loader was checked on raw training tiles, the supplied test manifest, and temporary fixtures covering shapes, normalization, ROI separation, path relocation, augmentation alignment, and target/input separation. The notebook code and configuration references were checked after removing the old utilities. A full GPU training run remains unverified on this CPU-only machine with missing training dependencies; use the smoke command before a long run.

## Notebook run sequence

1. Enable a GPU in Colab or Kaggle. Put the modified SADER code in `/content/SADER` or `/kaggle/working/SADER`.
2. Set `TRAIN_ROOT`, `TEST_ROOT`, and `TEST_MANIFEST` to your separately downloaded files. Set `EPOCHS`, `BATCH_SIZE`, and `NUM_WORKERS` in the first code cell.
3. Install dependencies and run the config and smoke-test cells. Training/test subprocesses use Python's unbuffered output and an explicit run name.
4. Run the training cell. It sets `RUN_NAME` and `RUN_DIR`, displays progress, and saves checkpoints/CSV metrics.
5. Run checkpoint selection and epoch plots. The plot cell reads that run's `testtube/version_*/metrics.csv`.
6. Run the test cell and results-table cell. Testing loads your trained checkpoint and writes a separate test run.

The generated notebook config is saved outside SADER's `configs` directory. All notebook `main.py` commands supply `--name` so the original configuration-derived naming check is bypassed correctly. Training uses `--no-test true`; the later notebook cell tests the selected checkpoint, rather than automatically testing the final in-memory training weights. Training/validation loss is reported in diffusion-loss units; validation/test image metrics use SADER's normalized reflectance units. Full GPU execution still needs to be verified on your runtime.
