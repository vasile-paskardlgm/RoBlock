# Local datasets for RoBlock

**Datasets are not included in this code release.** Download the matching FuxiCTR/BARS CTR dataset releases yourself and extract them into your local repository. Large datasets, encoded features, preprocessing artifacts, checkpoints, and logs must not be committed or included in the code archive. Installing `fuxictr` does not install these datasets.

## Official sources

- [FuxiCTR benchmark links](https://github.com/reczoo/FuxiCTR#benchmarking)
- [BARS CTR benchmark](https://openbenchmark.github.io/BARS/CTR)
- [RecZoo dataset catalog](https://github.com/reczoo/RecData#ctr-prediction)

Use the exact dataset variants below; other variants or raw source datasets may have different splits, headers, or preprocessing.

| Dataset version | Download and dataset description | Required extracted CSV files |
| --- | --- | --- |
| `Criteo_x1` | [RecZoo release](https://huggingface.co/datasets/reczoo/Criteo_x1/tree/main) | `train.csv`, `valid.csv`, `test.csv` |
| `Avazu_x4` | [RecZoo release](https://huggingface.co/datasets/reczoo/Avazu_x4/tree/main) | `train.csv`, `valid.csv`, `test.csv` |
| `TaobaoAd_x1` | [RecZoo release](https://huggingface.co/datasets/reczoo/TaobaoAd_x1/tree/main) | `train.csv`, `test.csv` |

Check the upstream dataset cards for extraction instructions, integrity checks, and applicable dataset terms. You do not need to copy the complete FuxiCTR or BARS repository into this repository.

## Recommended local layout

After downloading and extracting the selected dataset, put its CSV splits at these paths relative to the RoBlock repository:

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

Only place datasets you intend to run. Flatten an extra archive folder if necessary so the CSV files sit directly under the dataset-version directory, not under another nested copy of the directory name. Keep the release headers unchanged. The `datasets/` directories in a clean checkout are empty or absent by design; they are not missing code modules.

From the repository directory, run the corresponding experiment:

```bash
python run_expid.py --config ./config/ --expid RoBlock_criteo_x1 --gpu 0
python run_expid.py --config ./config/ --expid RoBlock_avazu_x4 --gpu 0
python run_expid.py --config ./config/ --expid RoBlock_taobaoad_x1 --gpu 0
```

Run one at a time unless your hardware supports simultaneous dataset loading and models. Use `--gpu -1` for CPU execution. The training entry point **never downloads datasets**; it only reads local files, encodes local CSV data if needed, and trains the model.

## Generated features and cache reuse

FuxiCTR stores encoded data under the version directory's processed dataset ID:

| Dataset version directory | Processed dataset ID |
| --- | --- |
| `Criteo_x1` | `criteo_x1_7b681156` |
| `Avazu_x4` | `avazu_x4_3bbbc4c9` |
| `TaobaoAd_x1` | `taobaoad_x1_2753db8a` |

For example:

```text
data/datasets/Avazu_x4/avazu_x4_3bbbc4c9/
  feature_map.json
  train.parquet
  valid.parquet
  test.parquet
```

The first Criteo/Avazu run encodes the local CSVs using the configured feature schema. With the supplied TaobaoAd configuration, the entry point first looks for encoded Parquet files and their feature map. If no feature map exists, it recognizes `train.csv` and `test.csv` in `data/datasets/TaobaoAd_x1/` and encodes those local files automatically. No first-run YAML edit is required for this recommended layout. Existing encoded artifacts take precedence; use a fresh data root when changing the schema or encoding rules.

The supplied TaobaoAd protocol uses `test.csv` as the source of both `valid.parquet` and `test.parquet`, because this dataset release does not provide a validation split. These two outputs contain the same examples and are not an independent test protocol. For independent model selection, split validation data from training and configure those explicit paths; the automatic TaobaoAd CSV recognition is limited to the supplied default encoded paths and does not override custom split paths.

If you already have matching FuxiCTR-encoded Parquet artifacts, copy the feature map and encoded splits together to the processed directory, then set the dataset entry's `data_format: parquet` and corresponding split paths. The supplied TaobaoAd entry already uses this mode. A generic CSV-to-Parquet conversion is not sufficient: categorical IDs, sequence encoding, and the feature map must agree. Only reuse trusted preprocessing artifacts.

See the main [README](../README.md) for the complete cache configuration, block streaming, model parameters, and training outputs.

## Optional download helper

Manual download and local placement are the primary workflow. If you prefer the helper, invoke it explicitly from the repository directory:

```bash
bash prepare_datasets.sh criteo
bash prepare_datasets.sh avazu
bash prepare_datasets.sh taobaoad
```

The helper requires `wget` and Python. It downloads the RecZoo archives to the recommended directories, preserves existing CSV splits, and deletes archives only after successful extraction. Running it without arguments selects Criteo and Avazu, not TaobaoAd. Check available disk space before downloading; neither the archive nor the extracted/encoded data is part of the code release.
