import sys, json; sys.path.insert(0,".build/real")
from shapes import *
P0=json.load(open(R+"poses.json")); nm=lambda i:(FINGERS+("","","","","palm"))[F_[i]]+f"{K_[i]}@{U_[i]:.2f}"
for n in sys.argv[1:]:
    P,G=world(rows({**P0[n],"wrist":(0,0)})); c=P[B_]+np.einsum("nij,nj->ni",G[B_],O_); d=RAD[I]+RAD[J]-np.linalg.norm(c[I]-c[J],axis=1)
    print(n,"|",", ".join(f"{nm(I[q])}~{nm(J[q])} {d[q]:.1f}" for q in np.argsort(-d)[:9] if d[q]>1.5))
    for f in FINGERS: print("   ",f,"middle joint",P[AT[f+"_02"]].round(0),"end joint",P[AT[f+"_03"]].round(0),"tip",where(f+"/3/0.95/tip",P,G)[0].round(0))
