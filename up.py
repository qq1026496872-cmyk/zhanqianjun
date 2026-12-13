import sys, time, torch, numpy as np
from PIL import Image
import spandrel
torch.set_num_threads(4)
src, out, dep = sys.argv[1:4]
t0=time.time()
m = spandrel.ModelLoader().load_from_file('RealESRGAN_x4plus.pth').model.eval()
im = np.asarray(Image.open(src).convert('RGB')).astype(np.float32)/255
H,W,_ = im.shape; T=256; P=16; S=4
res = np.zeros((H*S,W*S,3),np.float32)
with torch.no_grad():
  for y in range(0,H,T):
    for x in range(0,W,T):
      y0,x0=max(0,y-P),max(0,x-P); y1,x1=min(H,y+T+P),min(W,x+T+P)
      t=torch.from_numpy(im[y0:y1,x0:x1].transpose(2,0,1))[None]
      o=m(t)[0].clamp(0,1).numpy().transpose(1,2,0)
      oy,ox=(y-y0)*S,(x-x0)*S; hh=min(T,H-y)*S; ww=min(T,W-x)*S
      res[y*S:y*S+hh,x*S:x*S+ww]=o[oy:oy+hh,ox:ox+ww]
  print('esrgan',time.time()-t0,flush=True)
big=Image.fromarray((res*255+.5).astype(np.uint8))
# target 1.5x canvas width 1620
tw=1620; th=round(H*tw/W)
big.resize((tw,th),Image.LANCZOS).save(out)
from transformers import pipeline
pipe=pipeline('depth-estimation',model='depth-anything/Depth-Anything-V2-Base-hf',device=-1)
d=pipe(Image.open(src).convert('RGB').resize((W*2,H*2),Image.BICUBIC))['predicted_depth']
d=d.squeeze().numpy(); d=(d-d.min())/(d.max()-d.min()+1e-6)
Image.fromarray((d*65535).astype(np.uint16)).resize((tw,th),Image.BICUBIC).save(dep)
print('done',time.time()-t0)
