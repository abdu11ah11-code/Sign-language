import sys; from PIL import Image
out,cols,w,*f=sys.argv[1:]; cols,w=int(cols),int(w); I=[Image.open(x).convert("RGBA") for x in f]; h=[round(i.height*w/i.width) for i in I]; H=max(h); s=Image.new("RGB",(cols*w,-(-len(I)//cols)*H),(36,54,214))
for k,i in enumerate(I): i=i.resize((w,h[k]),Image.LANCZOS); s.paste(i,(k%cols*w,k//cols*H),i)
s.save(out); print(s.size)
