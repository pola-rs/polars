#!/usr/bin/env bash
# Downloads the GeoPolars guides at the given ref into the user guide.
# Their nav comes along as `.nav.md` files, so a plain `zensical build` includes them.
# The examples import GeoPolars, so install it at the same ref.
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
