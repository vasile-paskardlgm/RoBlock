# RoBlock: Wide and Deep Scaling of Recommender Systems via Embedding Collapse Mitigation

PyTorch code release for the RoBlock paper, prepared for AAAI 2027. The implementation uses [FuxiCTR](https://github.com/reczoo/FuxiCTR) for configuration-driven training and evaluation on Criteo, Avazu, and TaobaoAd.

**Datasets are not distributed with this repository.** Obtain the matching dataset versions from the FuxiCTR/BARS CTR dataset sources, extract them into your local repository using the layout below, and then run RoBlock. Installing FuxiCTR does not download the datasets. The training entry point reads local data and never downloads it automatically.

RoBlock combines independent base embeddings, spectrum rebalancing, component decoupling with HSIC regularization, multi-head embedding regeneration, and heterogeneous feature interactions. Blocks use residual connections, and their representations are averaged before CTR prediction.

## 1. Environment

Reference environment: Python 3.8.20, PyTorch 2.0.1, FuxiCTR 2.3.2, and Polars 0.19.0. The pinned dependencies keep preprocessing and training APIs consistent; check compatibility separately if changing versions.

Run these commands from the repository directory:

```bash
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

For CPU-only execution, replace the PyTorch installation command with:

```bash
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
```

GPU execution requires a compatible driver. `torchvision` and `torchaudio` are not required; `wget` is needed only if you choose the optional dataset download helper.

## 2. Download datasets and place them locally

Follow the official dataset sources linked from:

- [FuxiCTR benchmarks](https://github.com/reczoo/FuxiCTR#benchmarking)
- [BARS CTR benchmark](https://openbenchmark.github.io/BARS/CTR)
- [RecZoo dataset catalog](https://github.com/reczoo/RecData#ctr-prediction)

Download the **exact versions** used by the configuration. Different versions can have different splits, headers, and encoding rules.

| Dataset version | Dataset description and downloads | Experiment ID |
| --- | --- | --- |
| `Criteo_x1` | [RecZoo Criteo_x1](https://huggingface.co/datasets/reczoo/Criteo_x1/tree/main) | `RoBlock_criteo_x1` |
| `Avazu_x4` | [RecZoo Avazu_x4](https://huggingface.co/datasets/reczoo/Avazu_x4/tree/main) | `RoBlock_avazu_x4` |
| `TaobaoAd_x1` | [RecZoo TaobaoAd_x1](https://huggingface.co/datasets/reczoo/TaobaoAd_x1/tree/main) | `RoBlock_taobaoad_x1` |

Extract the downloaded splits and place them under the RoBlock repository as follows:

```text
data/
  README.md
  datasets/
    Criteo_x1/
      train.csv
      valid.csv
      test.csv
    Avazu_x4/
      train.csv
      valid.csv
      test.csv
    TaobaoAd_x1/
      train.csv
      test.csv
```

Prepare only the dataset you want to run. If an archive adds an extra enclosing folder, move the CSV splits into the paths shown above. Keep their release headers unchanged, follow the upstream dataset terms, and use the dataset cards' integrity checks. You do not need to copy the complete FuxiCTR/BARS repositories here. Empty or absent dataset directories in a code-only checkout are expected.

### Local preprocessing and generated artifacts

The provided configuration assumes the local layout above:

- **Criteo/Avazu:** the first run encodes the local CSV files with FuxiCTR and writes a feature map plus Parquet splits. Avazu preprocessing derives hour, weekday, and weekend from the original timestamp, with Sunday=0 and Saturday=6.
- **TaobaoAd:** the dataset YAML retains its encoded-Parquet configuration. If its feature map is absent and the recommended local `train.csv`/`test.csv` files are present, the entry point automatically encodes those local files. No first-run YAML change or network request is needed. If encoded files already exist, they are used instead.

Generated files follow these processed dataset IDs:

| Dataset directory | Processed dataset ID |
| --- | --- |
| `Criteo_x1` | `criteo_x1_7b681156` |
| `Avazu_x4` | `avazu_x4_3bbbc4c9` |
| `TaobaoAd_x1` | `taobaoad_x1_2753db8a` |

For example:

```text
data/datasets/TaobaoAd_x1/taobaoad_x1_2753db8a/
  feature_map.json
  train.parquet
  valid.parquet
  test.parquet
```

The TaobaoAd schema retains shared sequence embeddings, pre-padding, maximum history length 50, and `group_id` metadata. FuxiCTR pools sequence embeddings before they enter RoBlock; metadata is not embedded.

**TaobaoAd split protocol:** this release has `train.csv` and `test.csv`, but no validation split. The supplied configuration uses `test.csv` as the source of both encoded validation and test data. These outputs contain the same examples; they are not an independent held-out test. For independent tuning, create validation data from training and configure explicit split paths. Automatic CSV recognition is limited to the supplied default encoded paths and does not override custom splits.

### Reuse FuxiCTR-encoded data

If you already have encoded Parquet splits, copy them together with their matching `feature_map.json` into the processed dataset directory. For Criteo/Avazu, update the relevant dataset entry's mode and split paths; for example, retain the Avazu schema and update these fields:

```yaml
data_format: parquet
data_root: ./data/datasets/Avazu_x4/
rebuild_dataset: false
train_data: ./data/datasets/Avazu_x4/avazu_x4_3bbbc4c9/train.parquet
valid_data: ./data/datasets/Avazu_x4/avazu_x4_3bbbc4c9/valid.parquet
test_data: ./data/datasets/Avazu_x4/avazu_x4_3bbbc4c9/test.parquet
```

The supplied TaobaoAd configuration already points to encoded Parquet. A generic conversion from CSV to Parquet is insufficient: FuxiCTR categorical IDs, sequences, and the feature map must agree. Reuse only trusted preprocessing artifacts.

FuxiCTR reuses an existing feature map even with `rebuild_dataset: true`. After changing the feature schema or encoding rules, use a fresh data root or explicitly rebuild the processed artifacts; the flag alone does not invalidate an existing cache.

### Optional explicit download helper

Manual download and local placement are the primary workflow. You can alternatively invoke:

```bash
bash prepare_datasets.sh criteo
bash prepare_datasets.sh avazu
bash prepare_datasets.sh taobaoad
```

The helper uses the RecZoo download endpoints and writes CSV splits to the recommended directories without overwriting existing splits. Archives are removed after successful extraction. Without arguments it selects Criteo and Avazu, not TaobaoAd. Check disk space first; archives, extracted datasets, and encoded features can be large. Set `PYTHON` if the Python executable is not named `python`.

The helper runs only when explicitly invoked. It is not called by training. See [data/README.md](data/README.md) for the standalone local-data guide.

## 3. Train and evaluate

After the selected dataset is present locally:

```bash
python run_expid.py --config ./config/ --expid RoBlock_criteo_x1 --gpu 0
python run_expid.py --config ./config/ --expid RoBlock_avazu_x4 --gpu 0
python run_expid.py --config ./config/ --expid RoBlock_taobaoad_x1 --gpu 0
```

Run commands one at a time unless your hardware supports concurrent dataset loading and models. Use `--gpu -1` for CPU execution. GPU indices refer to the devices visible to the process, for example after setting `CUDA_VISIBLE_DEVICES`.

The entry point loads `Base` plus the selected model experiment and merges its dataset entry. Relative configuration, data, and output paths are resolved from the repository directory, even if the entry point is invoked from another working directory.

Each run prepares or loads local data, trains with validation-based checkpointing and early stopping, reloads the best checkpoint, and evaluates validation and test data. Set `test_data: null` to skip test evaluation.

```text
data/models/<dataset_name>/<dataset_id>/<experiment_id>.model
data/models/<dataset_name>/<dataset_id>/<experiment_id>.log
config_roblock.csv
```

The CSV appends timestamps, experiment/dataset IDs, and validation/test metrics without machine-specific command paths. Reusing an experiment ID overwrites its checkpoint and log, so give retained configurations distinct experiment IDs.

## 4. Tune model hyperparameters

Edit `Base` to change shared settings, or override settings in a dataset-specific experiment. Python constructor defaults and YAML architecture defaults use the same naming and values.

| Parameter | Role and tuning considerations |
| --- | --- |
| `embedding_dim` | Base embedding width \(K\); controls embedding-table memory and interaction capacity. Embedded fields must share a common output width. |
| `block_dim` | Representation width \(D\) passed between RoBlocks. |
| `num_blocks` | Number of stacked RoBlocks \(L\); must be positive. |
| `num_components` | Component count \(M\). Positive values set it explicitly; `0` selects `block_dim // embedding_dim + 1`. More components increase embedding memory and pairwise HSIC cost. |
| `interaction_types` | Candidate list from `FM`, `CIN`, `DNN`, `DCN`. A singleton list uses that expert everywhere. Otherwise seeded sampling with replacement chooses the experts; each block uses at least two distinct types when at least two components and distinct candidates are available. An empty list selects all four candidates. |
| `hsic_weight` | Nonnegative HSIC coefficient. `0` disables its contribution and computation. Tune jointly with depth: block penalties are summed, not averaged across blocks. |
| `use_spectrum_rebalancing` | Enables training-time rank-one spectrum rebalancing. Evaluation uses unadjusted representations. |
| `use_hsic` | Enables training-time component regularization when `hsic_weight` is positive. |
| `spectrum_power_iterations`, `spectrum_num_vectors` | Positive power-iteration count and random-vector count for spectrum rebalancing. |
| `projection_hidden_dim` | Hidden width shared by embedding, decoupling, and interaction projection MLPs. |
| `router_hidden_dim` | Hidden width of the multi-head embedding regeneration router. |
| `head_hidden_dims` | Exactly two positive prediction-head hidden widths. |
| `fm_rank`, `fm_num_layers`, `fm_hidden_dim` | FM projection rank, total number of Linear layers in its dense projection (including output), and hidden width. |
| `cin_hidden_dims` | Nonempty CIN channel-width list; list length determines CIN depth. |
| `dnn_hidden_dims` | DNN expert hidden widths; an empty list uses a single Linear projection. |
| `cross_num_layers` | Number of CrossNetV2 residual cross layers in the DCN expert. |

The training objective is

\[
\mathcal{L} = \mathcal{L}_{\mathrm{BCE}} + \mathcal{L}_{\mathrm{reg}} + \lambda_{\mathrm{HSIC}} \sum_{l=1}^{L} \operatorname{mean}_{b}\bigl[\mathrm{HSIC}_{l,b}\bigr],
\]

where \(\lambda_{\mathrm{HSIC}}\) is `hsic_weight`. The implementation uses linear-kernel cross-covariance between component embeddings, centered over fields within each example and averaged over component pairs. One component or one field yields zero HSIC. Prediction uses the mean representation of all stacked blocks.

Training settings include `learning_rate`, `batch_size`, `epochs`, `early_stop_patience`, `embedding_regularizer`, `net_regularizer`, `seed`, and `clip_grad`. Use `clip_grad: false` to disable clipping. RoBlock architecture parameters are explicit constructor arguments; legacy model-key spellings raise a migration error instead of silently changing nothing.

For a separate experiment, add:

```yaml
RoBlock_avazu_custom:
    <<: *default_avazu
    embedding_dim: 12
    block_dim: 32
    num_blocks: 3
    num_components: 3
    interaction_types: [FM, DNN]
    hsic_weight: 0.005
```

```bash
python run_expid.py --config ./config/ --expid RoBlock_avazu_custom --gpu 0
```

These running configurations support using and extending RoBlock; they are not a record of the paper's hyperparameter search or a guarantee of its reported metrics. Select width, depth, component count, HSIC strength, and expert capacity on validation data under your memory budget, and keep independent final test data out of model selection. Changing the seed can change initialization and sampled expert assignments; assignments are logged.

## 5. Code organization and naming

```text
config/
  dataset_config.yaml       Dataset schema and local paths
  model_config.yaml         Training and RoBlock model settings
data/
  README.md                 Dataset sources and local directory guide
src/
  roblock.py                RoBlock model, depth aggregation, and loss
  roblock_layers.py         Encoding, decoupling, regeneration, and prediction
  feature_interactions.py   Named FM/CIN/DNN/DCN experts and seeded sampling
  embedding_ops.py          Spectrum rebalancing and pairwise HSIC tensor operations
  validation.py             Shared parameter validation
run_expid.py                Local-data training and evaluation entry point
prepare_datasets.sh         Optional, explicitly invoked dataset download helper
fuxictr_version.py          FuxiCTR compatibility check
requirements.txt            Pinned dependencies
```

Python modules use lowercase `snake_case`, classes use `PascalCase`, and functions/attributes use `snake_case`. Dimensions use `*_dim`/`*_dims`, and counts use `num_*`. Named interaction classes are `FactorizationMachineInteraction`, `CompressedInteractionExpert`, `DenseInteractionExpert`, and `CrossInteractionExpert`; `FM`/`CIN`/`DNN`/`DCN` remain concise configuration identifiers, not inconsistent Python class names.

The model remains `RoBlock` for configuration lookup. Framework hooks such as `forward` and `compute_loss`, and preprocessing methods `convert_hour`, `convert_weekday`, and `convert_weekend`, retain the names required by PyTorch/FuxiCTR and the dataset YAML. Checkpoints use the current module layout; older development checkpoints are not automatically migrated.

## 6. Practical notes

- Missing local datasets are expected in a clean code release. Follow the official download links and local layout; do not upload data to resolve the message.
- Missing feature maps: provide matching encoded artifacts or the recommended local CSV layout. Raw Parquet alone is insufficient.
- Singleton final training batches use the prediction head's running BatchNorm statistics; larger training batches use normal batch statistics.
- Out-of-memory errors: lower `batch_size`, `num_components`, embedding/block width, block count, or expert/projection capacity. Default non-streaming loading also holds encoded data in host memory.
- Block-based loading requires `streaming: true` and split paths pointing to directories of encoded Parquet blocks. Use `data_block_size` during CSV preprocessing under a fresh data root; it does not eliminate preprocessing memory use.
- `.gitignore` preserves `data/README.md` while excluding local datasets, generated artifacts, logs, environments, and credentials. Empty dataset directories do not need to be tracked. Review any artifacts you intentionally publish for private paths and metadata.

## Acknowledgments

We acknowledge [FuxiCTR](https://github.com/reczoo/FuxiCTR), [BARS](https://github.com/reczoo/BARS), [Multi-Embedding](https://github.com/thuml/Multi-Embedding), and [GE4Rec](https://github.com/USTC-StarTeam/GE4Rec). The FuxiCTR-derived entry point retains its upstream license notice. Follow the respective dataset terms when obtaining or redistributing data.
