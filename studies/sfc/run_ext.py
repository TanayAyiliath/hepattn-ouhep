"""Extended orderings: shifted eta bands, multi-order unions, z0 hypotheses, by pT and window."""
import sys, glob, numpy as np, pandas as pd
from events import load_sample_parquet
from metrics import gaps, score, score_union, pt_table, key_band
ids=sorted(int(p.split("/")[-1][5:14]) for p in glob.glob("/home/user/sfcdata/f3_filtered/*.parquet"))
evs=[load_sample_parquet("/home/user/sfcdata",i) for i in ids]
def kb(df,w,shift=0.0,z0=0.0):
    eta=np.arcsinh((df.z.to_numpy()-z0)/df.r.to_numpy())
    return key_band(df,w,eta=eta+4-((eta+4)//w)*0+shift*w*0+0*eta if False else eta+shift*w)
O={}
for w in (0.5,1.0,2.0):
    for s in (0.0,0.5):
        O[f"band{w}_sh{s}"]=lambda df,w=w,s=s: kb(df,w,s)
for z in (-0.1,-0.05,0.05,0.1):
    O[f"band1.0_z{z}"]=lambda df,z=z: kb(df,1.0,0,z)
O["phi"]=lambda df: df.phi.to_numpy()
G={k:[] for k in O}
for e in evs:
    for k,f in O.items(): G[k].append(gaps(e,f(e)))
G={k:pd.concat(v,keys=range(len(v))).reset_index(level=0).assign(pid=lambda d:d.level_0*10**12+d.pid) for k,v in G.items()}
R,TR={},{}
for k,g in G.items(): R[k],TR[k]=score(g)
C={"U:band1.0 sh0+sh0.5":["band1.0_sh0.0","band1.0_sh0.5"],
   "U:band0.5 sh0+sh0.5":["band0.5_sh0.0","band0.5_sh0.5"],
   "U:band2.0 sh0+sh0.5":["band2.0_sh0.0","band2.0_sh0.5"],
   "U:band1.0 sh0+0.5+z±5cm":["band1.0_sh0.0","band1.0_sh0.5","band1.0_z-0.05","band1.0_z0.05"],
   "U:band1.0 + z±5,±10cm":["band1.0_sh0.0","band1.0_z-0.05","band1.0_z0.05","band1.0_z-0.1","band1.0_z0.1"],
   "U:phi+band1.0 sh0+sh0.5":["phi","band1.0_sh0.0","band1.0_sh0.5"]}
for k,ks in C.items(): R[k],TR[k]=score_union([G[x] for x in ks])
t=pd.DataFrame(R).T
pd.set_option("display.width",250)
print(t[[f"chain@{w}" for w in (8,16,32,64,128,512)] if "chain@8" in t else [f"chain@{w}" for w in (16,32,64,128,512)]+["pair@32","gapmed","gap90"]].sort_values("chain@32",ascending=False).round(3).to_string())
print(pd.DataFrame({k:pt_table(TR[k],32) for k in ["phi","band1.0_sh0.0","U:band1.0 sh0+sh0.5","U:band1.0 sh0+0.5+z±5cm"]}).T.round(3).to_string())
t.to_csv("out_metrics_ext.csv")
