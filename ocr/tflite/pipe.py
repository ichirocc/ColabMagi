# PP-OCRv5 mobile on made-up pages with four back ends; prints the lines read per page.
import sys,glob,struct,json,re,time,numpy as np,cv2,onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
D='/tmp/ocrt'
kanji=set(open('/home/user/mptranslation/app-rs/src/kanji.txt').read().strip())
def ours(s): return all(not('\u3400'<=c<='\u9fff' or '\uac00'<=c<='\ud7a3') or c in kanji or c=='々' for c in s)
lst=open(f'{D}/PP-OCRv5_mobile_rec.yml').read().split('character_dict:')[1].splitlines()[1:]
signs=[None]
for l in lst:
    s=l.lstrip()
    if not s.startswith('- '): break
    s=s[2:]
    if s.startswith("'") and s.endswith("'"): s=s[1:-1].replace("''","'")
    signs.append(s if ours(s) else None)
signs.append(' ')
okidx=np.array([i==0 or signs[i] is not None for i in range(len(signs))])
def load(f):
    b=open(f,'rb').read(); w,h=struct.unpack('<II',b[:8]); return np.frombuffer(b[8:],np.uint8).reshape(h,w,4)[:,:,:3].copy()
class Onnx:
    def __init__(s,f): s.m=ort.InferenceSession(f,providers=['CPUExecutionProvider'])
    def __call__(s,x): return s.m.run(None,{'x':x})[0]
class Lite:
    def __init__(s,f):
        s.m=Interpreter(f,num_threads=4); s.m.allocate_tensors(); s.i=s.m.get_input_details()[0]; s.o=s.m.get_output_details()[0]
    def __call__(s,x):
        x=x.transpose(0,2,3,1)  # NCHW -> NHWC
        i=s.i
        if i['dtype']!=np.float32:
            sc,zp=i['quantization']; ii=np.iinfo(i['dtype']); x=np.clip(np.round(x/sc+zp),ii.min,ii.max).astype(i['dtype'])
        s.m.set_tensor(i['index'],x); s.m.invoke(); y=s.m.get_tensor(s.o['index'])
        if s.o['dtype']!=np.float32:
            sc,zp=s.o['quantization']; y=(y.astype(np.float32)-zp)*sc
        return y
MEAN=np.array([0.485,0.456,0.406],np.float32);STD=np.array([0.229,0.224,0.225],np.float32)
def det_in(im,fixed):
    h,w=im.shape[:2]
    if fixed:
        k=1024/max(h,w); W,H=1024,1024
    else:
        k=min(1280/max(h,w),2.0); W,H=max(32,round(w*k/32)*32),max(32,round(h*k/32)*32)
    r=cv2.resize(im,(max(1,round(w*k)),max(1,round(h*k))) if fixed else (W,H),interpolation=cv2.INTER_AREA)
    c=np.full((H,W,3),255,np.uint8); c[:r.shape[0],:r.shape[1]]=r
    x=((c/255.-MEAN)/STD).astype(np.float32).transpose(2,0,1)[None]
    kx,ky=(1/k,1/k) if fixed else (w/W,h/H)
    return x,kx,ky
def boxes(p,kx,ky):
    m=(p>0.3).astype(np.uint8); n,lab=cv2.connectedComponents(m,connectivity=8); out=[]
    for i in range(1,n):
        ys,xs=np.nonzero(lab==i)
        if p[ys,xs].mean()<0.6 or len(xs)<4: continue
        pts=np.stack([xs,ys],1).astype(np.float32)
        (cx,cy),(bw,bh),a=cv2.minAreaRect(np.concatenate([pts,pts+[1,0],pts+[0,1],pts+[1,1]]).astype(np.float32))
        if min(bw,bh)<3: continue
        more=bw*bh*1.5/(bw+bh); bw+=more; bh+=more
        if bh>bw: bw,bh=bh,bw; a+=90
        if a>45: a-=180
        if a<-45: a+=180
        out.append(((cx*kx,cy*ky),(bw*kx,bh*ky),a))
    out.sort(key=lambda b:b[0][1]); rows=[]
    for b in out:
        if rows and abs(b[0][1]-rows[-1][0][0][1])<0.5*max(b[1][1],rows[-1][0][1][1]): rows[-1].append(b)
        else: rows.append([b])
    return [b for r in rows for b in sorted(r,key=lambda b:b[0][0])]
def crop(im,b):
    (cx,cy),(bw,bh),a=b; W=max(1,int(np.ceil(48*bw/max(bh,1))))
    M=cv2.getRotationMatrix2D((cx,cy),a,1.0); M[:,2]+= [bw/2-cx,bh/2-cy]
    r=cv2.warpAffine(im,M,(int(round(bw)),int(round(bh))),flags=cv2.INTER_LINEAR,borderValue=(255,255,255))
    return cv2.resize(r,(min(W,3200),48),interpolation=cv2.INTER_AREA)
def rx(strip): return ((strip/255.-0.5)/0.5).astype(np.float32).transpose(2,0,1)[None]
def ctc(y):
    y=np.where(okidx[None,:],y,-1); best=y.argmax(1); t=[];prev=0
    for b in best:
        if b!=prev and b!=0: t.append(signs[b])
        prev=b
    return ''.join(t), y.max(1)[best!=0].mean() if (best!=0).any() else 0.0
def pieces(s,width=304):
    """cut a 48-high line at the palest column near each 300 dots"""
    out=[];x=0;W=s.shape[1];ink=(255-s.min(2)).sum(0)
    while W-x>width:
        lo,hi=x+200,x+width
        cut=lo+int(np.argmin(ink[lo:hi])); out.append(s[:,x:cut]); x=cut
    out.append(s[:,x:]); return out
def ctcpos(y):
    y=np.where(okidx[None,:],y,-1); best=y.argmax(1); out=[];prev=0
    for t,b in enumerate(best):
        if b!=prev and b!=0: out.append((t,signs[b],y[t].max()))
        prev=b
    return out
def windows(s,rec,W=320,O=96):
    """overlapping 320-wide windows; each letter is taken from the window where it sits in the middle part"""
    L=s.shape[1]
    if L<=W: return [((t+0.5)*8,c,pr,0) for t,c,pr in ctcpos(rec(rx(pad(s,W,0)))[0])],L
    starts=list(range(0,L-W,W-O))+[L-W]; got=[]
    for i,x0 in enumerate(starts):
        y=rec(rx(s[:,x0:x0+W]))[0]; k=W/y.shape[0]
        lo=0 if i==0 else x0+O/2; hi=L if i==len(starts)-1 else x0+W-O/2
        for t,c,pr in ctcpos(y):
            ax=x0+(t+0.5)*k
            if lo<=ax<hi: got.append((ax,c,pr,i))
    return got,L
def pad(p,width=320,m=8):
    c=np.full((48,width,3),255,np.uint8); c[:,m:m+p.shape[1]]=p; return c
def tiled(im,det,T=1024,O=128):
    x,kx,ky=det_in(im,False); _,_,H,W=x.shape
    bg=((1-MEAN)/STD).astype(np.float32)[:,None,None]
    P=np.zeros((H,W),np.float32); step=T-O
    for y0 in range(0,max(1,H-O),step):
        for x0 in range(0,max(1,W-O),step):
            t=np.broadcast_to(bg,(3,T,T)).copy(); part=x[0,:,y0:y0+T,x0:x0+T]; t[:,:part.shape[1],:part.shape[2]]=part
            o=det(t[None]); o=o[0,0] if o.shape[1]==1 else o[0,:,:,0]
            P[y0:y0+T,x0:x0+T]=np.maximum(P[y0:y0+T,x0:x0+T],o[:part.shape[1],:part.shape[2]])
    return P,kx,ky
def read(im,det,rec,fixed):
    import os
    if fixed and os.environ.get('DETFIX','1')=='1': p,kx,ky=tiled(im,det)
    else:
        x,kx,ky=det_in(im,False); o=det(x); p=o[0,0] if o.shape[1]==1 else o[0,:,:,0]
    lines=[]
    for b in boxes(p,kx,ky):
        s=crop(im,b)
        if fixed and os.environ.get('RECFIX','1')=='1':
            got,_=windows(s,rec); got.sort(); keep=[]
            for g in got:
                if any(h[1]==g[1] and h[3]!=g[3] and abs(h[0]-g[0])<30 for h in keep[-3:]): continue
                keep.append(g)
            got=keep; t=''.join(g[1] for g in got)
            if not got or np.mean([g[2] for g in got])<float(os.environ.get('SURE','0.5')): continue
        else:
            t,sure=ctc(rec(rx(s))[0])
            if sure<0.5: continue
        if t.strip(): lines.append(t)
    return lines
if __name__=='__main__':
    kind=sys.argv[1]; pages=sys.argv[2]
    if kind=='onnx': det,rec,fixed=Onnx(f'{D}/orig/det.onnx'),Onnx(f'{D}/orig/rec.onnx'),False
    elif kind=='onnxfixed': det,rec,fixed=Onnx(f'{D}/orig/det.onnx'),Onnx(f'{D}/orig/rec.onnx'),True
    else: det,rec,fixed=Lite(sys.argv[3]),Lite(sys.argv[4]),True
    for f in sorted(glob.glob(f'{pages}/*.bgra')):
        n=f.split('/')[-1][:-5]; t0=time.time(); L=read(load(f),det,rec,fixed)
        print(f'PP {n} x {int((time.time()-t0)*1000)} ms (k) [] {json.dumps(chr(10).join(L),ensure_ascii=False)} unread',flush=True)
