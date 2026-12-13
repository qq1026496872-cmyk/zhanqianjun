import subprocess,numpy as np,cv2
W,H=180,320
p=subprocess.Popen(['ffmpeg','-v','error','-i','/workspace/work/deliver/c.mp4','-vf','scale=%d:%d,format=gray'%(W,H),'-f','rawvideo','-'],stdout=subprocess.PIPE)
prev=None; res=[]
while True:
    b=p.stdout.read(W*H)
    if len(b)<W*H: break
    g=np.frombuffer(b,np.uint8).reshape(H,W)
    if prev is None: res.append((0,0,0,0,0)); prev=g; continue
    fl=cv2.calcOpticalFlowFarneback(prev,g,None,0.5,3,15,3,5,1.2,0)
    sc=fl[int(H*.30):int(H*.55), int(W*.1):int(W*.9)].reshape(-1,2)
    arm=fl[int(H*.78):int(H*.98), int(W*.65):int(W*.98)].reshape(-1,2)
    ms=np.median(sc,0); ma=np.median(arm,0)
    # local wobble: spread of scene flow after removing median
    wob=np.median(np.abs(sc-ms))
    res.append((ms[0],ms[1],ma[0],ma[1],wob)); prev=g
np.save('/tmp/flow.npy',np.array(res)); print(len(res))
