"""A skeleton where a real hand has it. The character's own finger joints sit right under the skin of the back of the hand and
too far from the knuckles, so its fists came out short and round. Here every joint sits where its creases say it is, inside the finger."""
import json, numpy as np
R=".build/real/"; D=np.pi/180; FINGERS=("thumb","index","middle","ring","pinky")
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def turn(a,t):
    x,y,z=a; k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+np.sin(t)*k+(1-np.cos(t))*(k@k)
src=np.load(R+"source.npz"); V,Q=src["verts"]*1000,src["quads"]; T=np.r_[Q[:,[0,1,2]],Q[:,[0,2,3]]]
def section(p,d,keep=None):
    """Points where the skin crosses the plane through p facing d, only the ring around p."""
    s=(V-p)@d; seg=[]; E=np.unique(np.sort(np.r_[Q[:,[0,1]],Q[:,[1,2]],Q[:,[2,3]],Q[:,[3,0]]],1),axis=0); a,b=E[:,0],E[:,1]; m=(s[a]*s[b]<0); t=s[a[m]]/(s[a[m]]-s[b[m]]); x=V[a[m]]+(V[b[m]]-V[a[m]])*t[:,None]
    return x[np.linalg.norm(x-p,axis=1)<(keep or 16)]
# heights of the creases and knuckles in the texture (mm above the wrist), read off the straight-on pictures
STATION=dict(index=(83.5,123.0,145.0),middle=(84.5,127.5,152.0),ring=(80.5,120.5,145.0),pinky=(69.0,99.7,119.0))
DEEP=dict(index=0.40,middle=0.40,ring=0.40,pinky=0.40)
TIP={f:np.array(t)*1000 for f,t in json.load(open(R+"../hand/hand.json"))["tips"].items()}; OLD=dict(zip(json.load(open(R+"../hand/hand.json"))["bones"],np.array(json.load(open(R+"../hand/hand.json"))["rest"])*1000))
def build():
    J,back={}, {}
    for f,(m,p,d) in STATION.items():
        o=[OLD[f"{f}_0{k}"] for k in (1,2,3)]+[TIP[f]]; line=np.array(o)
        at=lambda y:np.array([np.interp(y,line[:,1],line[:,c]) for c in range(3)])
        for k,y in ((2,p),(3,d)):
            c=at(y); way=unit(at(y+9)-at(y-9)); r=section(c+np.array([0,0,3.5]),way,14);
            side=unit(np.cross(way,[0,0,1.0])); up=np.cross(side,way); up=up if up[2]>0 else -up            # up = to the palm
            z,x=(r-c)@up,(r-c)@side; J[f,k]=c+side*(x.max()+x.min())/2+up*(z.min()+0.47*(z.max()-z.min())); back[f,k]=(z.max()-z.min(),x.max()-x.min())
        # the knuckle: on the line of the finger, eleven millimetres under the back of the hand
        d2=unit(J[f,3]-J[f,2]); c=J[f,2]-d2*(J[f,2][1]-m)/d2[1]; col=V[(np.abs(V[:,1]-m)<4)&(np.abs(V[:,0]-c[0])<5)]; J[f,1]=np.array([c[0],m,col[:,2].min()+(11.0 if f!="pinky" else 10.0)]); back[f,1]=(col[:,2].max()-col[:,2].min(),0)
        J[f,4]=TIP[f]
        way=unit(J[f,3]-J[f,2]); e=J[f,3]; r=section(e+way*12,way,14); z=r[:,2]; tip=V[np.argmax((V-J[f,3])@way-1e3*(np.linalg.norm(np.cross(V-J[f,3],way),axis=1)>9))]; J[f,4]=J[f,3]+way*((tip-J[f,3])@way)
    return J,back

def ring(p,d,keep):
    """The skin around p across the direction d, as a closed ring (convex enough), with its middle and its wide and thin ways."""
    r=section(p,d,keep); c=(r.max(0)+r.min(0))/2; u=unit(np.cross(d,[0.3,0.1,1.0])); w=np.cross(d,u); a=np.c_[(r-p)@u,(r-p)@w]
    from scipy.spatial import ConvexHull
    h=a[ConvexHull(a).vertices]; x,y=h.T; x2,y2=np.roll(x,-1),np.roll(y,-1); k=x*y2-x2*y; A=k.sum()/2; m=np.array([((x+x2)*k).sum(),((y+y2)*k).sum()])/(6*A)
    ang=np.linspace(0,np.pi,181); e=np.c_[np.cos(ang),np.sin(ang)]; wide=(h@e.T).max(0)-(h@e.T).min(0); i=wide.argmax()
    return p+u*m[0]+w*m[1], u*e[i,0]+w*e[i,1], wide[i], wide[(i+90)%180]
def skeleton():
    """name -> (parent, place, hinge axis or None); mm, hand space."""
    J,_=build(); z=lambda x,y,deep:V[(np.abs(V[:,1]-y)<4)&(np.abs(V[:,0]-x)<5)][:,2].min()+deep
    J["pinky",1]=np.array([-29.3,69.0,z(-29.3,69,10.0)]); J["ring",1]=np.array([-12.2,80.5,z(-12.2,80.5,11.0)])
    tip=V[np.argmax(V@unit([0.42,0.86,0.27])-1e3*(V[:,0]<55))]; ip=np.array([62.0,69,23]); w=unit(tip-ip)
    for _ in range(6): ip=ring(ip,w,15)[0]; w=unit(tip-ip)
    J["thumb",4],J["thumb",3]=ip+w*((tip-ip)@w),ip
    nail=ring(ip+w*11,w,15)[1]; d=unit([0.30,0.915,0.27]); J["thumb",2]=ip-d*30.0; J["thumb",1]=J["thumb",2]-unit([0.62,0.71,0.31])*44.5
    out={"lowerarm":(None,np.array([0,-242.0,0]),None),"hand":("lowerarm",np.zeros(3),None)}
    HX={}
    # every finger bends in its own plane, and the planes lean towards the root of the thumb (degrees: first joint, other joints)
    LEAN=dict(index=(0,4),middle=(2,7),ring=(5,11),pinky=(9,15))
    for f in FINGERS[1:]:
        for k in (1,2,3): a=unit(J[f,k+1]-J[f,k]); h=np.array([1.0,0,0]); h=unit(h-a*(h@a)); HX[f,k]=turn(a,LEAN[f][min(k,2)-1]*D)@h
    a=[unit(J["thumb",k+1]-J["thumb",k]) for k in (1,2,3)]; 
    # the thumb bends towards its pad: hinge so that turning by a positive angle brings the tip to the palm
    for k in (1,2,3):
        h=unit(nail-a[k-1]*(nail@a[k-1])); pad=np.cross(h,a[k-1]); HX["thumb",k]=h if pad@np.array([-1,0,0.3])>0 else -h
    for f in ("ring","pinky"): b=np.array([-6.0,12,2]) if f=="ring" else np.array([-12.0,10,3]); out[f+"_00"]=("hand",b,unit([1,0.10,0]) if f=="ring" else unit([1,0.25,0]))
    for f in FINGERS:
        for k in (1,2,3): out[f"{f}_0{k}"]=((f+"_00" if f in ("ring","pinky") else "hand") if k==1 else f"{f}_0{k-1}",J[f,k],HX[f,k])
    return out,{f:J[f,4] for f in FINGERS}
if __name__=="__main__":
    S,tips=skeleton()
    for n,(p,x,h) in S.items(): print(f"{n:10} {str(p):10}",np.round(x,1),None if h is None else np.round(h,2))
    print({f:np.round(t,1).tolist() for f,t in tips.items()})
    q=S["thumb_03"][1]; print("thumb ring",[np.round(a,2) for a in ring(q+unit(tips["thumb"]-q)*11,unit(tips["thumb"]-q),15)])
    json.dump({"bones":{n:[p,x.tolist(),None if h is None else h.tolist()] for n,(p,x,h) in S.items()},"tips":{f:t.tolist() for f,t in tips.items()}},open(R+"skeleton.json","w"))
