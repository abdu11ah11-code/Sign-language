"""The hand for the page: the arm below the cuff cut off, and the skin laid out again so it fills one picture. -> page.npz"""
import numpy as np, cv2
R=".build/real/"; CUT=-0.040; PAD=5                 # metres below the wrist, pixels round every piece
def main(PX=6.0):
    z=np.load(R+"source.npz"); V,Q,uv=z["verts"],z["quads"],z["uv"]-[2,0]; keep=np.flatnonzero(V[Q][:,:,1].max(1)>CUT); Q,uv=Q[keep],uv[keep]
    # corners that share a point and a place in the picture are one
    key=np.c_[Q.reshape(-1,1),(uv.reshape(-1,2)*2**20).round().astype(np.int64)]; one,first,c=np.unique(key,axis=0,return_index=True,return_inverse=True); c=c.reshape(-1,4); at=uv.reshape(-1,2)[first]; vert=one[:,0]
    root=np.arange(len(one))
    def find(a):
        while root[a]!=a: root[a]=root[root[a]]; a=root[a]
        return a
    for q in c:
        for k in q[1:]: root[find(k)]=find(q[0])
    lab=np.array([find(i) for i in range(len(one))]); lab=np.unique(lab,return_inverse=True)[1]; n=lab.max()+1
    # every piece at the same scale (pixels per millimetre), turned if that packs better
    P=V[Q]*1000; a3=(np.linalg.norm(np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]),axis=1)+np.linalg.norm(np.cross(P[:,3]-P[:,0],P[:,2]-P[:,0]),axis=1))/2; U=uv; cr=lambda a,b:np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]); a2=(cr(U[:,1]-U[:,0],U[:,2]-U[:,0])+cr(U[:,3]-U[:,0],U[:,2]-U[:,0]))/2
    f=lab[c[:,0]]; pieces=[]
    for i in range(n):
        s=np.sqrt(a3[f==i].sum()/a2[f==i].sum())*PX; m=lab==i; nail=(f==i).sum()<120 and a3[f==i].sum()<400
        if nail: s*=1.35
        lo,hi=at[m].min(0),at[m].max(0); pieces.append([i,lo,(hi-lo)*s,s,(f==i).sum()])
    best=None
    for W in range(1024,1700,32):
        for turn in (0,1):
            boxes=[]
            for i,lo,wh,s,k in pieces:
                w,h=np.ceil(wh).astype(int)+2*PAD; t=(h>w) if turn else (w>h); boxes.append((i,(h,w) if t else (w,h),t))
            boxes.sort(key=lambda b:-b[1][1]); sky=[0]*W; put={}; ok=True
            for i,(w,h),t in boxes:
                if w>W: ok=False; break
                S=np.array(sky); tops=[S[x:x+w].max() for x in range(0,W-w+1,4)]; x=int(np.argmin(tops))*4; y=int(tops[x//4]); sky[x:x+w]=[y+h]*w; put[i]=(x,y,t)
            if ok:
                H=max(sky)
                if best is None or max(W,H)<max(best[0],best[1]) or (max(W,H)==max(best[0],best[1]) and W*H<best[0]*best[1]): best=(W,H,put)
    W,H,put=best; size=int(np.ceil(max(W,H)/32)*32); new=np.zeros_like(at)
    for i,lo,wh,s,k in pieces:
        x,y,t=put[i]; m=lab==i; p=(at[m]-lo)*s+PAD
        if t: p=np.c_[p[:,1],wh[0]+2*PAD-p[:,0]]                        # a quarter turn, never mirrored
        new[m]=(p+[x,y])/size
    used,back=np.unique(vert,return_inverse=True); print("pieces",n,"size",W,H,"->",size,"corners",len(one),"points",len(used),"faces",len(Q),"filled %.2f"%(a3.sum()*PX*PX/size**2))
    np.savez(R+"page.npz",keep=keep,quads=c,vert=back,used=used,uv=new,size=size,px=PX)
    im=np.full((size,size,3),40,np.uint8)
    for q in c: cv2.polylines(im,[(np.c_[new[q][:,0],1-new[q][:,1]]*size).round().astype(int)],True,(90,200,90),1)
    cv2.imwrite(R+"uv.png",im)
main()
