import sys, os, numpy as np
R=".build/real/"; out={}
for n in sys.argv[2:]:
    z=np.load(R+f"flesh/{n}.npz"); out[n]=z["v"]; out["loose_"+n]=z["loose"]
np.savez(R+sys.argv[1],**out)
