"""How loose the skin on the back of each joint is for a pose: 1 when straight, almost nothing when fully bent."""
import json, numpy as np
from shapes import V,NAMES,AT,REST,TIP,FINGERS,unit,R
def loose(p):
    W=np.load(R+"weights.npy"); out=np.zeros(len(V))
    for f in FINGERS:
        k=[AT[f"{f}_0{i}"] for i in (1,2,3)]; own=W[:,k].sum(1); J=[REST[i] for i in k]+[TIP[f]]; L=[np.linalg.norm(J[i+1]-J[i]) for i in range(3)]; w2=unit(J[2]-J[1]); t=(V-J[1])@w2; b=(p[f][2],p[f][3]) if f!="thumb" else (p[f][3],p[f][4])
        s=[np.clip(1-x/62,0.05,1)**1.2 for x in b]; m=np.clip((t-L[1]*0.45)/(L[1]*0.2),0,1); v=s[0]*(1-m)+s[1]*m; out=np.where(own>0.4,v,out)
    return out
