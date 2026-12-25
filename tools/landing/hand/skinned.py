"""Every pose with plain skinning: a quick look before the flesh is worked out."""
import sys, json, os, numpy as np; sys.path.insert(0,".build/real")
from shapes import R,V,REST,world,rows; from loose import loose
W=np.load(R+"weights_new.npy"); poses=json.load(open(R+"poses.json")); out={"level":np.array(2)}
def lbs(P,G): return np.einsum("nb,bni->ni",W,np.einsum("bij,bnj->bni",G,V[None]-REST[:,None])+P[:,None])
for n,p in poses.items(): out[n]=lbs(*world(rows(p)))/1000; out["loose_"+n]=loose(p)
np.savez(R+"quick.npz",**out)
