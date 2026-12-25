#!/usr/bin/env bash
# Compiles GLSL 450 shaders to Vulkan 1.1 SPIR-V, validates each with spirv-val,
# and records checksums in spv/SUMS.
# Building ps2-gs-vk needs none of this: compiled spv/*.spv are committed in git.
# Usage: build.sh [OUTPUT_DIR]
set -euo pipefail
export LC_ALL=C
cd "$(dirname "$0")"
out=${1:-spv}
mkdir -p "$out"

compile() {
  local name=$1
  local ext=${2:-comp}
  local out_name=${3:-$name}
  glslc --target-env=vulkan1.1 -O -o "$out/$out_name.spv" "$name.$ext"
  spirv-val --target-env vulkan1.1 "$out/$out_name.spv"
}

compile raster vert raster_vert
compile raster frag raster_frag
compile vram_blit
compile tex_decode
compile deinterlace
compile fxaa

if (($# == 0)); then
  { glslc --version | tr '\n' ';'; echo; cksum -- *.comp *.vert *.frag build.sh spv/*.spv; } >spv/SUMS
fi
