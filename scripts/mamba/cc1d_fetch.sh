#!/bin/bash
# Item 1 (2026-12-06), step 1 of 3, CPU job: fetch the prebuilt causal_conv1d wheel that matches the worktree's mamba env
# (torch 2.9 / cu12 / cxx11abiTRUE / cp312) and unpack it into an OVERLAY dir. The env itself is not touched here:
# cc1d_gpu.sh compares pre-install (no overlay) against post-install (overlay on PYTHONPATH), and cc1d_install.sh
# copies the overlay into the env's site-packages only if that comparison passes and the new setting is faster.
#   sbatch -J m_cc1d_fetch -t 00:20:00 scripts/mamba/m_cpu.sbatch bash scripts/mamba/cc1d_fetch.sh
set -euo pipefail
D=/scratch/tanay/mamba/cc1d; mkdir -p "$D"; cd "$D"
python - <<'PY'
import torch, sys
print("env torch", torch.__version__, "cuda", torch.version.cuda, "cxx11abi", torch._C._GLIBCXX_USE_CXX11_ABI, "python", sys.version.split()[0])
assert torch.__version__.startswith("2.9") and torch.version.cuda.startswith("12") and torch._C._GLIBCXX_USE_CXX11_ABI and sys.version_info[:2] == (3, 12)
PY
python - "$D" <<'PY'
# newest Dao-AILab/causal-conv1d release asset named ...+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
import json, re, sys, urllib.request
D = sys.argv[1]
req = urllib.request.Request("https://api.github.com/repos/Dao-AILab/causal-conv1d/releases?per_page=30", headers={"User-Agent": "hepattn-mamba-setup"})
rel = json.load(urllib.request.urlopen(req, timeout=60))
pat = re.compile(r"causal_conv1d-([\d.]+(?:\.post\d+)?)\+cu12torch2\.9cxx11abiTRUE-cp312-cp312-linux_x86_64\.whl$")
cands = []
for r in rel:
    for a in r.get("assets", []):
        m = pat.match(a["name"])
        if m:
            cands.append((tuple(int(x) for x in re.findall(r"\d+", m.group(1))), a["name"], a["browser_download_url"]))
print("matching assets:", [c[1] for c in sorted(cands)])
if not cands:
    sys.exit("NO MATCHING WHEEL (torch2.9 / cu12 / cxx11abiTRUE / cp312)")
_, name, url = max(cands)
print("chosen:", name, url)
urllib.request.urlretrieve(url, f"{D}/{name}")
open(f"{D}/WHEEL", "w").write(f"{D}/{name}\n")
PY
W=$(cat "$D/WHEEL"); ls -la "$W"; sha256sum "$W" | tee "$D/WHEEL.sha256"
rm -rf "$D/overlay"; mkdir -p "$D/overlay"
python -m zipfile -e "$W" "$D/overlay"
ls "$D/overlay"
grep -E '^(Name|Version|Requires-Dist)' "$D"/overlay/causal_conv1d-*.dist-info/METADATA || true
echo "FETCH PASS"
