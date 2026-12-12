import json
for l in open('results_deta.jsonl'):
    r=json.loads(l); print(f"{r['mixer']:5s} {r['order']:20s} {r['block']:4d} ep{r['epochs']} MAE {r['qpt_MAE']:.4f} med {r['qpt_medAE']:.4f} sign {r['charge_acc']:.3f} byPt {r['MAE_by_pt[0.6,1,2,4,inf]']} t {int(r['time_s'])}")
