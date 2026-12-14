"""Diff two merged (--print_config) configs. Exit 1 if anything differs outside the encoder block and the run name.

Usage: cfgdiff.py REF NEW [--allow key1,key2,...]  (extra allowed keys/prefixes, e.g. trainer.default_root_dir)
"""
import sys

import yaml

ALLOWED = ("name", "model.name", "trainer.logger.init_args.name", "model.model.init_args.encoder")


def flat(d, p=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out.update(flat(v, f"{p}.{k}" if p else str(k)))
        return out
    if isinstance(d, list):
        out = {}
        for i, v in enumerate(d):
            out.update(flat(v, f"{p}[{i}]"))
        return out or {p: []}
    return {p: d}


extra = sys.argv[sys.argv.index("--allow") + 1].split(",") if "--allow" in sys.argv else []
ALLOWED = ALLOWED + tuple(extra)
a, b = (flat(yaml.safe_load(open(f))) for f in sys.argv[1:3])
bad = 0
for k in sorted(set(a) | set(b)):
    if a.get(k, "<absent>") != b.get(k, "<absent>"):
        ok = any(k == x or k.startswith(x + ".") for x in ALLOWED)
        bad += not ok
        print(f"  {'ok ' if ok else 'BAD'} {k}: {a.get(k, '<absent>')!r} -> {b.get(k, '<absent>')!r}")
print(f"  config diff: {bad} disallowed differences -> {'PASS' if bad == 0 else 'FAIL'}")
sys.exit(1 if bad else 0)
