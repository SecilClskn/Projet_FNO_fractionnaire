import sys, time, numpy as np
sys.path.insert(0,'src'); from generer_donnees import generer
t0=time.time()
f,x,t,infos=generer('burgers',1200,2048,1.0,11,0.001,1.5,0.001,1e-4,0)
f=f[:,:,::2].astype(np.float32); x=x[::2]
infos+=' | simulé sur 2048 points (dt=1e-4), gardé 1024 points'
np.savez_compressed('/mnt/user-data/outputs/burgers_choc_nu0.001.npz',u=f,x=x,t=t,infos=infos)
print(infos); print('forme',f.shape,'min',f.min(),'max',f.max(),'temps',round(time.time()-t0),'s')
