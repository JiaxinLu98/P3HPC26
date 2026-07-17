#!/usr/bin/env bash
# Fetch the real CSPA facts and convert to .bin.
#
# NOTE: the canonical harp-lab/gdlog repo stores these via git-lfs, and LFS
# is DISABLED for that repo (403 from the batch API). The sibling repo
# harp-lab/gdlog-HIP commits the identical data as a plain zip
# (sha256 of httpd/assign.facts matches gdlog's LFS pointer oid
# 31402653628d...). We fetch from there.
set -euo pipefail
cd "$(dirname "$0")"

ZIP_URL="https://raw.githubusercontent.com/harp-lab/gdlog-HIP/main/data/dataset/cspa_datasets.zip"

if [ ! -f cspa_datasets.zip ]; then
    curl -fL "$ZIP_URL" -o cspa_datasets.zip
fi
unzip -o -q cspa_datasets.zip -d raw

for ds in httpd postgresql linux; do
    python3 convert_facts.py "raw/${ds}" "../public/data/cspa/${ds}"
done
