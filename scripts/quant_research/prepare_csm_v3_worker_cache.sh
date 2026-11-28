#!/usr/bin/env bash
set -euo pipefail

repo=/mnt/bn/aigc-algorithm-group/qyd/pp/MyMultiFactorsQuantitativeTrading
source_dataset="$repo/output/alpha_model_v2/csm_mlp_data_v1_oof2022_2025_6y"
source_sequence="$repo/output/alpha_model_v2/csm_v3_sequence_index_l20_2014_2025"
cache=/dev/shm/csm_v3_cache

rm -rf "$cache"
mkdir -p "$cache/dataset/canonical" "$cache/dataset/folds"
cp -aL "$source_dataset/dataset_manifest.json" "$cache/dataset/"

printf "%s\n" $(seq 2014 2025) |
  xargs -P4 -I{} cp -aL \
    "$source_dataset/canonical/year={}" \
    "$cache/dataset/canonical/"

printf "%s\n" 2022 2023 2024 2025 |
  xargs -P4 -I{} cp -aL \
    "$source_dataset/folds/fold={}" \
    "$cache/dataset/folds/"

cp -aL "$source_sequence" "$cache/sequence"

test -f "$cache/sequence/_SUCCESS.json"
for year in $(seq 2014 2025); do
  test -f "$cache/dataset/canonical/year=$year/_SUCCESS.json"
done
for year in 2022 2023 2024 2025; do
  test -f "$cache/dataset/folds/fold=$year/_SUCCESS.json"
done

du -sh "$cache"
touch "$cache/_SUCCESS"
