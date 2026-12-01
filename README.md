# TRIAGE

Code for my MSc dissertation in Artificial Intelligence, University of Bath, Academic Year 2026/27:

> Trifoglio, F. (2027) *TRIAGE: Separating Niche from Unpopular Items in Graph Collaborative Filtering via Variance-Adaptive Three-Way Alignment*. MSc dissertation. University of Bath.

## Layout

```
├── configs/<method>/<dataset>.yaml     # selected configuration of each method
├── scripts/
│   ├── amazon_books_2014.py            # download and preprocess Amazon-Book
│   ├── yelp_2018.py                    # download and preprocess Yelp2018
│   ├── gowalla.py                      # download and preprocess Gowalla
│   ├── <dataset>.log                   # preprocessing logs
│   ├── pc.py                           # apply popularity compensation to a trained run
│   ├── train_hpo.py                    # hyperparameter search for trainable methods
│   └── score_hpo.py                    # hyperparameter search for popularity compensation
└── src/
    ├── triage/                         # TRIAGE
    ├── baselines/                      # baselines
    └── common/
        ├── preprocessing/              # dataset preprocessing
        ├── training/                   # training and evaluation
        └── hpo/                        # hyperparameter search
```

`<method>` is `triage`, `lightgcn`, `simgcl`, `amssm`, `aurl` or `pc`. `<dataset>` is `amazon_books_2014`, `yelp_2018` or `gowalla`.

See [`src/baselines/README.md`](src/baselines/README.md) for how the baselines are organised.

## Usage

### 1. Install uv

On Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For other methods, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Set up the environment

Install the dependencies and create your `.env` file:

```bash
uv sync
cp .env.example .env
```

Then set these variables in `.env`:

| Variable | Required | Description |
| --- | --- | --- |
| `DATASETS_HOME` | No | Absolute non-empty path where the datasets are saved to and/or they are read from. |
| `KAGGLE_API_TOKEN` | For `scripts/yelp_2018.py` | Kaggle API key for a password-based authorization flow |

The code does not load `.env` itself. Tell uv to load it, once per shell session:

```bash
export UV_ENV_FILE=.env
```

### 3. Generate the dataset splits

```bash
uv run python scripts/amazon_books_2014.py
uv run --extra data python scripts/yelp_2018.py
uv run python scripts/gowalla.py
```

> [!NOTE]
> Alternatively, the preprocessed splits used in the dissertation can be downloaded from [OneDrive](https://computingservices-my.sharepoint.com/:f:/g/personal/ft486_bath_ac_uk/IgA5ifeE60EZRpUdH6_OAoRcAZHScAJ6oqSoej9wjGkA268) (University of Bath account required; link expires on 2 December 2027). Place the `amazon_books_2014`, `yelp_2018` and `gowalla` folders in `DATASETS_HOME`.

### 4. Train a model and evaluate on test set

```bash
uv run python -m <entrypoint>.train --config configs/<method>/<dataset>.yaml \
    --override eval.test=True --out-dir results/<method>/<dataset>/seed_2022
```

`<entrypoint>` is `triage`, `baselines.lightgcn` and `baselines.simgcl`.

Replace `<entrypoint>` with `baselines.lightgcn`, and `<method>` with `aurl` or `amssm` to train AURL and AM-SSM, respectively.

The configs use CUDA by default. To run on CPU (not recommended for full experiments due to training time), add `--override device=cpu`.

### 5. Evaluate PC on test

```bash
uv run python -m baselines.lightgcn.train --config configs/lightgcn/<dataset>.yaml \
    --out-dir results/lightgcn/<dataset>/seed_2022

uv run python scripts/pc.py --config configs/pc/<dataset>.yaml \
    --run-dir results/lightgcn/<dataset>/seed_2022 \
    --out-dir results/pc/<dataset>/seed_2022
```

### 6. Tune hyperparameters using the dissertation protocol

For trainable methods:

```bash
uv run --extra search python scripts/train_hpo.py \
    --config configs/<method>/<dataset>.yaml \
    --space training.lr=float:1e-5:1e-3:log \
    --space training.batch_size=cat:1024,2048 \
    --override seed=2020 \
    --out-dir results/hpo/<method>/<dataset>
```

For PC:

```bash
uv run python -m baselines.lightgcn.train --config configs/lightgcn/<dataset>.yaml \
    --override seed=2020 --out-dir results/lightgcn/<dataset>/seed_2020

uv run --extra search python scripts/score_hpo.py \
    --run-dir results/lightgcn/<dataset>/seed_2020 \
    --space pc_a=float:1e-4:8:log \
    --space pc_b=float:0:1 \
    --seed-trial pc_a=1e-4,pc_b=0 \
    --out-dir results/hpo/pc/<dataset>
```

## Reproducibility

The benchmark results use five training seeds, **2021–2025**, for every method and dataset. The training configs default to seed 2022. To train with all five, for example TRIAGE on Gowalla:

```bash
for s in 2021 2022 2023 2024 2025; do
    uv run python -m triage.train --config configs/triage/gowalla.yaml \
        --override seed=$s --override eval.test=True \
        --out-dir results/triage/gowalla/seed_$s
done
```

Keep `training.val.seed` at 2020 when changing the training seed.

**Runs are not expected to match exactly.** Small numerical differences can grow during training, so two runs with the same seed and GPU model can still diverge.

## Results

The dissertation runs and analysis notebooks are in [ftrifoglio/TRIAGE-results](https://github.com/ftrifoglio/TRIAGE-results). The runs were produced with a development codebase, of which this repo is the cleaned-up release.

## Citing

If you find this repo helpful to your research, please cite the dissertation:

```bibtex
@mastersthesis{trifoglio2027,
  author  = {Trifoglio, Federico},
  title   = {{TRIAGE}: Separating Niche from Unpopular Items in Graph Collaborative Filtering via Variance-Adaptive Three-Way Alignment},
  school  = {University of Bath},
  address = {Bath, United Kingdom},
  year    = {2027},
  note    = {Unpublished manuscript}
}
```

## Licence

Copyright (c) 2026 Federico Trifoglio.

The code in this repo is licensed under the [MIT License](LICENSE).
