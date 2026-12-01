#!/usr/bin/env bash
# Downloads the GeoPolars guides and fuses them into the user guide.
# makes a combined `zensical.geo.toml` config with the GeoPolars nav merged in.
# Build with `zensical build -f zensical.geo.toml`.
# The docs CI uses `GEOPOLARS_REF` from `.github/workflows/docs-global.yml`.
set -euo pipefail

ref="${1:?usage: fetch_geo.sh <geopolars ref>}"

cd "$(dirname "$0")/../../../.."
download_dir="$(mktemp -d)"
trap 'rm -rf "$download_dir"' EXIT

curl -sSfL "https://github.com/pola-rs/geopolars/archive/$ref.tar.gz" |
    tar -xz -C "$download_dir" --strip-components=1

for dir in user-guide/geo development/geo src/python/user-guide/geo; do
    rm -rf "docs/source/$dir"
    cp -r "$download_dir/docs/source/$dir" "docs/source/$dir"
done
cp "$download_dir/docs/source/_build/API_REFERENCE_LINKS.yml" \
    docs/source/_build/API_REFERENCE_LINKS.geo.yml

python docs/source/_build/scripts/merge_geo_nav.py "$download_dir/docs/nav.toml" \
    >zensical.geo.toml
