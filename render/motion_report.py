import numpy as np,sys
m=np.load(sys.argv[1]); sx,sy,ax,ay,wob=[m[:,i]*6 for i in range(5)]
cuts=[('open',0.0),('plan',9.40),('wall',34.10),('crowd',51.12),('grid',60.80),('gate',66.70),('night',72.97),('go',80.62),('zhuque',88.82),('east',105.80),('market',115.90),('reprise',128.35),('curfew',141.54),('canal',147.77)]
N=len(sx)
def hp(x,k=11):
    return x-np.convolve(x,np.ones(k)/k,mode='same')
J=np.hypot(hp(sx),hp(sy)); R=np.hypot(hp(ax-sx),hp(ay-sy))
print('shot      t0     sceneJit  armRelJit  wobble   (px/frame @1080p, high-pass)')
for i,(s,t0) in enumerate(cuts):
    a=int(t0*30)+6; b=(int(cuts[i+1][1]*30) if i+1<len(cuts) else N)-6
    print(f"{s:8s} {t0:6.1f}  {np.sqrt(np.mean(J[a:b]**2)):7.2f}  {np.sqrt(np.mean(R[a:b]**2)):8.2f}  {np.mean(wob[a:b]):6.2f}")
