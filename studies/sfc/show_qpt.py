import json
for l in open('results_qpt.jsonl'):
    r=json.loads(l); print(f"{r['mixer']:5s} {r['order']:22s} {r['block']:4d} MAE {r['qpt_MAE']:.3f} med {r['qpt_medAE']:.3f} q-acc {r['charge_acc']:.3f} MAEpt {r['MAE_by_pt[0.6,1,2,4,inf]']} t {int(r['time_s'])}")
