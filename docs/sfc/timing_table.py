"""results/timing.md from a timing.sh output dir: median encoder / decoder / forward ms over the timed events per model,
plus the sort / unsort micro-benchmark.   python timing_table.py OUTDIR"""
import csv, glob, os, statistics, sys

d = sys.argv[1]
print(f"# sfc inference timing ({os.path.basename(d)})\n")
print("Batch 1, bf16-mixed, Compile as in the eval, epoch-9 checkpoints, median over the timed val events (after 10 warm-up), same GPU.\n")
print("| run | events | hits/event | encoder ms | decoder ms | total (forward) ms |\n|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{d}/*_events.csv")):
    rows = list(csv.DictReader(open(f)))
    if not rows:
        continue
    m = lambda k: statistics.median(float(r[k]) for r in rows)  # noqa: E731
    print(f"| {os.path.basename(f)[:-11]} | {len(rows)} | {m('n_hits'):.0f} | {m('encoder_ms'):.2f} | {m('decoder_ms'):.2f} | {m('forward_ms'):.2f} |")
sc = f"{d}/sortcost.csv"
if os.path.exists(sc):
    print("\nSort / unsort ops alone (sortcost.py: dim 256, bf16, 8 layers, K = 2 orders; median of 200 reps)\n")
    print("| hits | single order (1 sort + 1 unsort) ms | multi-order (1 argsort + 8 x gather/scatter) ms | extra ms |\n|---|---|---|---|")
    for r in csv.DictReader(open(sc)):
        print(f"| {r['n_hits']} | {float(r['single_ms']):.3f} | {float(r['multi_ms']):.3f} | {float(r['extra_ms']):.3f} |")
