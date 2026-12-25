"""put.py: change one letter's line in shapes.py"""
p=".build/real/shapes.py"
def put(**k):
    s=open(p).read(); L=s.split("\n")
    for n,v in k.items():
        for i,l in enumerate(L):
            if l.startswith(f'    "{n}":'): L[i]=f'    "{n}":{v},'; break
        else: raise SystemExit(n)
    open(p,"w").write("\n".join(L))
def swap(a,b):
    s=open(p).read(); assert s.count(a)==1,(s.count(a),a); open(p,"w").write(s.replace(a,b))
