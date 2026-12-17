#!/usr/bin/env bash
# Downloads the GeoPolars guides at the given ref into the user guide.
# Their nav comes along as `.nav.md` files, so a plain `zensical build` includes them.
# The examples import GeoPolars, so install the matching release from PyPI.
# The docs CI uses `v$GEOPOLARS_VERSION` from `.github/workflows/docs-global.yml`.
set -euo pipefail

ref="${1:?usage: fetch_geo.sh <geopolars ref>}"

cd "$(dirname "$0")/../../../.."
download_dir="$(mktemp -d)"
trap 'rm -rf "$download_dir"' EXIT

curl -sSfL "https://github.com/pola-rs/geopolars/archive/$ref.tar.gz" |
    tar -xz -C "$download_dir" --strip-components=1

# The guides are served under docs.pola.rs/user-guide/geo
rm -rf docs/source/user-guide/geo docs/source/src/python/geo
cp -r "$download_dir/docs/source/geo" docs/source/user-guide/geo
cp -r "$download_dir/docs/source/src/python/geo" docs/source/src/python/geo
cp "$download_dir/docs/source/_build/API_REFERENCE_LINKS.yml" \
    docs/source/_build/API_REFERENCE_LINKS.geo.yml
