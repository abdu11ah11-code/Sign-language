"""press.py NAME ... : works the flesh out for these handshapes -> flesh/NAME.npz (skin points in metres, bone turns, how loose the joints are)"""
import sys, os, json, time, numpy as np; sys.path.insert(0,".build/real")
import shapes as S; from flesh import Flesh; from loose import loose
os.makedirs(S.R+"flesh",exist_ok=True); poses=json.load(open(S.R+"poses.json")); F=Flesh()
if not os.path.exists(S.R+"weights_new.npy") or "weights" in sys.argv: np.save(S.R+"weights_new.npy",F.skin)
FIRST=set("M N T".split())                                             # the thumb goes in before the fingers close
def way(p,n):
    """How a hand really closes: the fingers curl from their ends, the thumb folds over them last (or goes in first)."""
    rest={f:[0,0,0,0] for f in S.FINGERS[1:]}
    def rot(t):
        curl=min(1,t*1.25); base=t; th=min(1,t/0.55) if n in FIRST else max(0,(t-0.35)/0.65); q={f:[p[f][0]*base,p[f][1]*min(1,t*1.6),p[f][2]*curl,p[f][3]*curl] for f in S.FINGERS[1:]}
        if n in FIRST: q={f:[a*max(0,(t-0.25)/0.75) for a in p[f]] for f in S.FINGERS[1:]}
        q["thumb"]=[a*th for a in p["thumb"]]; q["cup"]=[a*t for a in p.get("cup",(0,0))]; return S.rows(q)
    return rot
for n in sys.argv[1:]:
    if n=="weights": continue
    p=poses[n]; out,P,G=F.bend(way(p,n)); lbs=F.carry(S.V,F.skin,P,G); np.savez(S.R+f"flesh/{n}.npz",v=out/1000,lbs=lbs/1000,P=P/1000,G=G,loose=loose(p),pose=json.dumps(p)); print(n,"done",flush=True)
