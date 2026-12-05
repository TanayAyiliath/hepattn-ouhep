# Shared helpers for Mamba-arm job scripts (sourced).
# gpu_mem_log FILE: sample used GPU memory (MiB) every 10 s in the background for the life of the job.
gpu_mem_log() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 10 > "$1" 2>/dev/null & }
gpu_mem_peak() { sort -n "$1" 2>/dev/null | tail -1; }
# best_ckpt DIR: lowest finite val_loss checkpoint under DIR/*/ckpts (skips last.ckpt and nan/inf)
best_ckpt() { ls "$1"/*/ckpts/*.ckpt 2>/dev/null | python3 -c '
import sys, re, math
ok = []
for p in (l.strip() for l in sys.stdin):
    m = re.search(r"loss=([^/]+?)\.ckpt$", p)
    if not m: continue
    try: v = float(m.group(1))
    except ValueError: continue
    if math.isfinite(v): ok.append((v, p))
if not ok: sys.exit("best_ckpt: no finite checkpoint under " + sys.argv[1])
print(min(ok)[1])' "$1"; }
