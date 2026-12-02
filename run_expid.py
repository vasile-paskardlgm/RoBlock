# =========================================================================
# Copyright (C) 2024. The FuxiCTR Library. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================

"""Train and evaluate RoBlock with datasets already present on local disk."""

import argparse
import csv
import gc
import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path

import polars as pl

from fuxictr.features import FeatureMap
from fuxictr.preprocess import FeatureProcessor, build_dataset
from fuxictr.pytorch.dataloaders import RankDataLoader
from fuxictr.pytorch.torch_utils import seed_everything
from fuxictr.utils import load_config, print_to_json, set_logger

import src
from fuxictr_version import check_fuxictr_version


class AvazuFeatureProcessor(FeatureProcessor):
    """Implement the preprocessing methods named in the Avazu dataset YAML."""

    def convert_weekday(self, col_name=None):
        timestamp = pl.col("hour").str.slice(0, 6).str.strptime(pl.Date, format="%y%m%d")
        return timestamp.dt.weekday() % 7  # Sunday=0, Saturday=6

    def convert_weekend(self, col_name=None):
        timestamp = pl.col("hour").str.slice(0, 6).str.strptime(pl.Date, format="%y%m%d")
        return (timestamp.dt.weekday() >= 6).cast(pl.Int64)

    def convert_hour(self, col_name=None):
        return pl.col("hour").str.slice(6, 2).cast(pl.Int64)


def _encode_csv_splits(params, feature_map_path):
    """Encode local CSV files using the configured FuxiCTR schema."""
    if params.get("rebuild_dataset", True) and not feature_map_path.is_file():
        for split_key in ("train_data", "valid_data", "test_data"):
            split_path = params.get(split_key)
            if split_path and not Path(split_path).is_file():
                raise FileNotFoundError(
                    f"Local {split_key} is missing: {split_path}. Datasets are intentionally "
                    "not included in this code release. Download the matching FuxiCTR/BARS "
                    "dataset and follow data/README.md; training does not download data."
                )
    processor_class = (
        AvazuFeatureProcessor if "avazu" in params["dataset_id"].lower() else FeatureProcessor
    )
    feature_processor = processor_class(**params)
    params["train_data"], params["valid_data"], params["test_data"] = build_dataset(
        feature_processor, **params
    )
    params["data_format"] = "parquet"


def _bootstrap_taobaoad_csv(params, data_dir):
    """Recognize local TaobaoAd CSVs for the default encoded-data layout only."""
    if "taobao" not in params["dataset_id"].lower():
        return False
    for split in ("train", "valid", "test"):
        configured = params.get(f"{split}_data")
        if configured and Path(configured) != data_dir / f"{split}.parquet":
            return False
    raw_dir = Path(params["data_root"])
    train_csv = raw_dir / "train.csv"
    test_csv = raw_dir / "test.csv"
    if not train_csv.is_file() or not test_csv.is_file():
        return False
    logging.info(
        "Encoding local TaobaoAd CSV files. The supplied split protocol uses "
        "test.csv for both validation and test; see data/README.md."
    )
    test_enabled = bool(params.get("test_data"))
    params.update(
        data_format="csv", rebuild_dataset=True,
        train_data=str(train_csv), valid_data=str(test_csv),
        test_data=str(test_csv) if test_enabled else None,
    )
    return True


def prepare_feature_map(params):
    """Prepare or load local features without network access or dataset downloads."""
    dataset_id = params["dataset_id"]
    if not any(name in dataset_id.lower() for name in ("criteo", "avazu", "taobao")):
        raise ValueError("Supported datasets are Criteo, Avazu, and TaobaoAd.")
    data_dir = Path(params["data_root"]) / dataset_id
    feature_map_path = data_dir / "feature_map.json"
    if params["data_format"] == "parquet" and not feature_map_path.is_file():
        _bootstrap_taobaoad_csv(params, data_dir)
    if params["data_format"] == "csv":
        _encode_csv_splits(params, feature_map_path)
    elif params["data_format"] != "parquet":
        raise ValueError("data_format must be csv or parquet.")
    if not feature_map_path.is_file():
        raise FileNotFoundError(
            f"Local feature map is missing: {feature_map_path}. Supply matching "
            "FuxiCTR-encoded Parquet artifacts or prepare the local CSV layout in "
            "data/README.md. Datasets are not included in this repository."
        )
    for split_key in ("train_data", "valid_data", "test_data"):
        configured_path = params.get(split_key)
        if not configured_path:
            if split_key != "test_data":
                raise ValueError(f"{split_key} must be configured.")
            continue
        split_path = Path(configured_path)
        if params.get("streaming", False):
            exists = split_path.is_dir() and any(split_path.glob("*.parquet"))
        else:
            split_path = split_path if split_path.suffix == ".parquet" else Path(
                str(split_path) + ".parquet"
            )
            exists = split_path.is_file()
        if not exists:
            raise FileNotFoundError(
                f"Local processed {split_key} is missing: {split_path}. "
                "Check the local dataset layout described in data/README.md."
            )
    feature_map = FeatureMap(dataset_id, str(data_dir))
    feature_map.load(str(feature_map_path), params)
    logging.info("Feature specs: %s", print_to_json(feature_map.features))
    return feature_map


def parse_max_gradient_norm(value):
    """Translate clip_grad into the maximum gradient norm accepted by FuxiCTR."""
    if value is False:
        return math.inf
    if isinstance(value, bool):
        raise ValueError("clip_grad must be a positive number or false.")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("clip_grad must be a finite positive number or false.")
    return value


def append_experiment_results(config_dir, params, valid_result, test_result):
    """Append experiment identifiers and metrics without machine-specific paths."""
    result_path = Path(Path(config_dir).name + "_roblock.csv")
    needs_header = not result_path.exists() or result_path.stat().st_size == 0
    with result_path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if needs_header:
            writer.writerow(["timestamp", "exp_id", "dataset_id", "validation", "test"])
        writer.writerow([
            datetime.now().strftime("%Y%m%d-%H%M%S"),
            params["model_id"], params["dataset_id"],
            json.dumps(valid_result, sort_keys=True),
            json.dumps(test_result, sort_keys=True),
        ])
    logging.info("Results appended to %s", result_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="./config/", help="Configuration directory.")
    parser.add_argument(
        "--expid", default="RoBlock_criteo_x1",
        help="Experiment ID in model_config.yaml.",
    )
    parser.add_argument("--gpu", type=int, default=-1, help="GPU index; -1 selects CPU.")
    args = parser.parse_args()
    if args.gpu < -1:
        parser.error("--gpu must be -1 or a nonnegative device index.")
    os.chdir(Path(__file__).resolve().parent)
    check_fuxictr_version()
    params = load_config(args.config, args.expid)
    params["gpu"] = args.gpu
    max_gradient_norm = parse_max_gradient_norm(params.get("clip_grad", 10.0))
    set_logger(params)
    logging.info("Params: %s", print_to_json(params))
    seed_everything(seed=params["seed"])
    feature_map = prepare_feature_map(params)
    model_class = getattr(src, params["model"], None)
    if model_class is None or params["model"] not in src.__all__:
        raise ValueError(f"Unsupported model: {params['model']}.")
    model = model_class(feature_map, **params)
    model.count_parameters()
    train_gen, valid_gen = RankDataLoader(feature_map, stage="train", **params).make_iterator()
    model.fit(
        train_gen, validation_data=valid_gen,
        max_gradient_norm=max_gradient_norm, **params,
    )
    logging.info("****** Validation evaluation ******")
    valid_result = model.evaluate(valid_gen)
    del train_gen, valid_gen
    gc.collect()
    test_result = {}
    if params.get("test_data"):
        logging.info("******** Test evaluation ********")
        test_gen = RankDataLoader(feature_map, stage="test", **params).make_iterator()
        test_result = model.evaluate(test_gen)
    append_experiment_results(args.config, params, valid_result, test_result)


if __name__ == "__main__":
    main()
