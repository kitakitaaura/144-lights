#!/bin/sh
# Fetch onnxruntime-web (about 44 MB). The scripts go straight into site/. The two
# large .wasm files go to build/, and package_model.py splits them for hosting.
set -eu
version=1.31.1
cd "$(dirname "$0")/.."
mkdir -p site/vendor/ort build/ort
get() { curl -sSfL "https://cdn.jsdelivr.net/npm/onnxruntime-web@$version/dist/$1" -o "$2/$1"; }
for f in ort.webgpu.min.mjs ort-wasm-simd-threaded.asyncify.mjs ort.wasm.min.mjs ort-wasm-simd-threaded.mjs; do
  get "$f" site/vendor/ort
done
for f in ort-wasm-simd-threaded.asyncify.wasm ort-wasm-simd-threaded.wasm; do get "$f" build/ort; done
curl -sSfL "https://raw.githubusercontent.com/microsoft/onnxruntime/v$version/LICENSE" -o site/vendor/ort/LICENSE
