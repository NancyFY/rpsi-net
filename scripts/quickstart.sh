#!/usr/bin/env bash
# End-to-end run against the PhysioNet release.
#
# Usage:  scripts/quickstart.sh /path/to/wearable-device-dataset-...-1.0.1
set -euo pipefail

RAW="${1:?usage: quickstart.sh <path-to-extracted-release>}"

python -m pip install -e '.[baselines]'

rpsi preprocess --raw-root "$RAW" --cache-root data/processed
rpsi baseline   --cache-root data/processed --gbdt
rpsi train      --cache-root data/processed --output-root runs/default
rpsi evaluate   --output-root runs/default
