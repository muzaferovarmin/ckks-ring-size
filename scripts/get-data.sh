#!/usr/bin/env bash
# Downloads the YearPrediction MSD subset (UCI, 515,345 x 91) to data/YearPredictionMSD.txt and checks it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p data
test -f data/YearPredictionMSD.txt || {
    curl -fL -o data/yearpredictionmsd.zip https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip
    unzip -o data/yearpredictionmsd.zip -d data
    rm data/yearpredictionmsd.zip
}
echo "4b6f8e50235b359e01689ae7fb33ad0f89677e9a15f25f3d6259327a6bb927bb  data/YearPredictionMSD.txt" | sha256sum -c -
