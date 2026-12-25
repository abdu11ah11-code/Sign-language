import bpy, numpy as np
s=bpy.context.scene; s.view_settings.view_transform="AgX"; s.view_settings.look="AgX - Medium High Contrast"; s.view_settings.exposure=0.18
rng=np.random.default_rng(1); n=64; base=np.array([0.40,0.20,0.15]); m=np.exp(rng.uniform(np.log(0.004),np.log(9),(n*n,1))); c=np.exp(rng.normal(0,0.35,(n*n,3))); a=base*m*c
im=bpy.data.images.new("t",n,n,float_buffer=True); px=np.c_[a,np.ones(n*n)].astype(np.float32); im.pixels.foreach_set(px.ravel()); s.render.image_settings.file_format="PNG"; s.render.image_settings.color_depth="16"
P=".build/real/"; im.save_render(P+"film.png",scene=s); np.save(P+"film.npy",a.reshape(n,n,3)[::-1])
