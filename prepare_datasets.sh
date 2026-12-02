#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$project_dir"
python_bin="${PYTHON:-python}"

# Downloads are optional and run only when this script is invoked explicitly.
if [[ "$#" -eq 0 ]]; then
    set -- criteo avazu
fi

for dataset in "$@"; do
    split_files=(train.csv valid.csv test.csv)
    case "$dataset" in
        criteo) dataset_name="Criteo_x1" ;;
        avazu) dataset_name="Avazu_x4" ;;
        taobaoad) dataset_name="TaobaoAd_x1"; split_files=(train.csv test.csv) ;;
        *) printf 'Usage: bash prepare_datasets.sh [criteo] [avazu] [taobaoad]\n' >&2; exit 2 ;;
    esac
    destination="data/datasets/$dataset_name"
    complete=true
    for split_file in "${split_files[@]}"; do
        if [[ ! -f "$destination/$split_file" ]]; then
            complete=false
        fi
    done
    if [[ "$complete" == true ]]; then
        printf 'Local dataset already present: %s\n' "$dataset_name"
        continue
    fi
    mkdir -p -- "$destination"
    archive="$destination/$dataset_name.zip"
    printf 'Downloading %s from the RecZoo dataset release\n' "$dataset_name"
    wget --continue --output-document="$archive" \
        "https://huggingface.co/datasets/reczoo/$dataset_name/resolve/main/$dataset_name.zip"
    "$python_bin" - "$archive" "$destination" "${split_files[@]}" <<'PY'
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

archive_path = Path(sys.argv[1])
destination = Path(sys.argv[2])
split_files = sys.argv[3:]
with ZipFile(archive_path) as archive:
    members = {}
    for split_file in split_files:
        matches = [
            member for member in archive.infolist()
            if not member.is_dir() and Path(member.filename).name == split_file
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Archive must contain exactly one {split_file}.")
        members[split_file] = matches[0]
    for split_file, member in members.items():
        output_path = destination / split_file
        if output_path.exists():
            continue
        temporary_path = output_path.with_suffix(".csv.partial")
        with archive.open(member) as source, temporary_path.open("wb") as target:
            shutil.copyfileobj(source, target)
        temporary_path.replace(output_path)
archive_path.unlink()
PY
    printf 'Prepared %s in %s\n' "$dataset_name" "$destination"
done
