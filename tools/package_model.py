"""Split the model into files of at most 20 MiB and write the manifest the page reads.

Small files give steady progress, survive a dropped connection better, and stay
under the per-file limit of common static hosts.
"""

import hashlib
import json
import shutil
import sys

from common import BUILD, MAX_TOKENS, ROOT, SITE_MODEL, gpt2_dir

CHUNK = 20 * 1024 * 1024
RUNTIME = {"webgpu": "ort-wasm-simd-threaded.asyncify.wasm", "wasm": "ort-wasm-simd-threaded.wasm"}


def entry(path, root):
    data = path.read_bytes()
    return dict(path=str(path.relative_to(root)), bytes=len(data),
                sha256=hashlib.sha256(data).hexdigest())


def split(data, stem, ext, site):
    parts = []
    for i in range(0, len(data), CHUNK):
        part = data[i:i + CHUNK]
        path = SITE_MODEL / f"{stem}-{hashlib.sha256(part).hexdigest()[:12]}{ext}"
        path.write_bytes(part)
        parts.append(entry(path, site))
    return parts


def main(name="q8"):
    site = ROOT / "site"
    shutil.rmtree(SITE_MODEL, ignore_errors=True)
    SITE_MODEL.mkdir(parents=True)
    chunks = split((BUILD / f"gpt2-heads-{name}.onnx").read_bytes(), "gpt2", ".bin", site)
    # The parts keep the .wasm ending so hosts that compress wasm still do.
    runtime = {backend: split((BUILD / "ort" / f).read_bytes(), f"ort-{backend}", ".wasm", site)
               for backend, f in RUNTIME.items()}
    for f in ("vocab.json", "merges.txt"):
        shutil.copyfile(gpt2_dir() / f, SITE_MODEL / f)
    manifest = dict(
        max_tokens=MAX_TOKENS,
        model=chunks,
        tokenizer=[entry(SITE_MODEL / "vocab.json", site), entry(SITE_MODEL / "merges.txt", site)],
        runtime=runtime)
    (SITE_MODEL / "manifest.json").write_text(json.dumps(manifest, indent=1))
    total = lambda *groups: sum(e["bytes"] for g in groups for e in g) / 1e6
    print(f"model {total(chunks):.1f} MB in {len(chunks)} files; full download "
          f"webgpu {total(chunks, manifest['tokenizer'], runtime['webgpu']):.1f} MB, "
          f"wasm {total(chunks, manifest['tokenizer'], runtime['wasm']):.1f} MB")


main(*sys.argv[1:])
