## Data

We use the LBBG_ZEEBRUGGE GPS tracking dataset from Movebank. After preprocessing, our experiments include 7,539,489 observations from 129 gulls. The data is split by individual into 90 training, 19 validation, and 20 test gulls.

## Getting Started

Run the following commands from the repository root to set up the Python environment:

```bash
bash setup_env.sh
source .venv/bin/activate
```

The cleaned GPS data is available under [Releases](../../releases). Download `gps_cleaned.parquet` and run the following by replacing the file path with the location of the downloaded dataset:

```bash
python scripts/prepare_data.py --parquet /path/to/gps_cleaned.parquet
```

## Training

The following commands can be used to train the models explored in this project. We use seed 123 throughout training.

### M0

```bash
python -u scripts/train_m0.py \
    --epsilon 0.01 \
    --batch-size 64 \
    --lr 0.001 \
    --hidden-size 128 \
    --seed 123 \
    --epochs 50 \
    --out-dir reproduced/m0
```

### M1

```bash
python -u src/evaluate_m1_personalization.py \
    --checkpoint reproduced/m0/best.pt \
    --split-file reference/split_support_32.npz \
    --seed 123 \
    --out-dir reproduced/m1
```

### M2

```bash
python -u src/train_m2_profile.py \
    --checkpoint reproduced/m0/best.pt \
    --indices data/selected/random_500000.npy \
    --split-file reference/split_support_32.npz \
    --support-budget 32 \
    --epochs 25 \
    --batch-size 64 \
    --lr 1e-4 \
    --weight-decay 1e-5 \
    --bottleneck 32 \
    --epsilon 0.01 \
    --seed 123 \
    --out-dir reproduced/m2
```

### M3

```bash
python -u scripts/evaluate_m3.py \
    --checkpoint reproduced/m0/best.pt \
    --seed 123 \
    --out-dir reproduced/m3
```

### Base MDN

```bash
python -u src/train_base_mdn.py \
    --split-file reference/split_support_32.npz \
    --seed 123 \
    --epochs 25 \
    --out-dir reproduced/base_mdn
```

### Movement-Aware MDN

```bash
python -u scripts/train_movement_aware_mdn.py \
    --seed 123 \
    --epochs 25 \
    --out-dir reproduced/movement_aware_mdn
```

### Coherent Movement-Aware MDN

```bash
python -u scripts/train_coherent_movement_aware_mdn.py \
    --seed 123 \
    --epochs 25 \
    --out-dir reproduced/coherent_movement_aware_mdn
```

## Reproducing the Results

The trained model checkpoints are included in this repository.

### Test Set Evaluation

The following command can be used to reproduce the reported test results for all nine models:

```bash
python -u scripts/evaluate_all_models_test.py --out-dir reproduced/test
```

### Validation Set Evaluation

To reproduce the validation results for the baselines and probabilistic models:

```bash
python scripts/evaluate_constant_velocity.py \
    --out-dir reproduced/baselines

python scripts/evaluate_base_mdn.py \
    --checkpoint results/base_mdn/latest.pt \
    --out-dir reproduced/base_val

python scripts/evaluate_movement_aware_mdn.py \
    --checkpoint results/movement_aware_mdn/best.pt \
    --out-dir reproduced/movement_val

python scripts/evaluate_coherent_movement_aware_mdn.py \
    --checkpoint results/coherent_movement_aware_mdn/best.pt \
    --out-dir reproduced/coherent_val
```

### Report Figures

```bash
python scripts/generate_report_figures.py
python scripts/generate_movement_calibration.py
python publication_figures/plot_relative_ade_change.py
python publication_figures/plot_calibration.py
```
