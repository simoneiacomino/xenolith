#!/bin/sh
set -eu

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"

ocloc=https://github.com/intel/compute-runtime/releases/download/26.05.37020.3
igc=https://github.com/intel/intel-graphics-compiler/releases/download/v2.28.4
fetch() {
    curl --fail --location --silent --show-error --retry 3 --output "$2" "$1/$2"
    printf '%s  %s\n' "$3" "$2" | sha256sum --check
}

fetch "$ocloc" intel-ocloc_26.05.37020.3-0_amd64.deb 542c204962fe704cbac3a4cc0c0c32c140b91799c349e92123912744e271d78b
fetch "$igc" intel-igc-core-2_2.28.4+20760_amd64.deb 3eea502b74ca57d6050e259838a91f5384805b5bb73c9fcecc055c6f8d32389f
fetch "$igc" intel-igc-opencl-2_2.28.4+20760_amd64.deb 9fae8175c95def354534e6d322dd1b2661eb92dec96916f50ee1f5d31c7a4f65

apt-get install -y --no-install-recommends ./*.deb
# IGC installs its frontend and compiler libraries under /usr/local/lib.
ldconfig
