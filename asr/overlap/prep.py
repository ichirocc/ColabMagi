# Data prep only: decode the public corpora to 16 kHz mono and mark speech every 20 ms with Silero VAD v5 (the app's VAD).
# Writes /home/user/data/solo/<lang>/<split>/<spk>/<id>.wav and manifest.tsv (lang split spk path frames20 speech20).
import sys, os, json, tarfile, zipfile, io, hashlib, random
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from concurrent.futures import ProcessPoolExecutor
D=os.environ.get('OVL_DATA','/home/user/data'); OUT=D+'/solo'; PER_SPK=int(os.environ.get('PER_SPK','40'))
def to16(x,sr):
    if x.ndim>1: x=x.mean(1)
    if sr!=16000:
        g=np.gcd(sr,16000); x=resample_poly(x,16000//g,sr//g)
    return x.astype(np.float32)
vad=None
def speech20(x):
    global vad
    if vad is None:
        import onnxruntime as ort, silero_vad
        p=os.path.join(os.path.dirname(silero_vad.__file__),'data','silero_vad.onnx')
        o=ort.SessionOptions(); o.intra_op_num_threads=1; vad=ort.InferenceSession(p,o)
    st=np.zeros((2,1,128),np.float32); ctx=np.zeros(64,np.float32); pr=[]
    for i in range(0,len(x)-511,512):
        ch=x[i:i+512]; inp=np.concatenate([ctx,ch])[None]
        out,st=vad.run(None,{'input':inp,'state':st,'sr':np.array(16000,np.int64)}); ctx=ch[-64:]; pr.append(out[0,0]>0.5)
    n=len(x)//320
    return ''.join('1' if (min((k*320+160)//512,len(pr)-1)>=0 and pr and pr[min((k*320+160)//512,len(pr)-1)]) else '0' for k in range(n))
def save(job):
    lang,split,spk,uid,x,sr=job
    x=to16(x,sr)
    if len(x)<16000*0.4: return None
    x=x/max(1e-4,np.abs(x).max())*0.5
    p=f'{OUT}/{lang}/{split}/{spk}/{uid}.wav'; os.makedirs(os.path.dirname(p),exist_ok=True); sf.write(p,x,16000,subtype='PCM_16')
    s=speech20(x); return f'{lang}\t{split}\t{spk}\t{p}\t{len(s)}\t{s}'
def split_of(spk):  # speakers split by hash: 70% train, 15% dev, 15% test
    h=int(hashlib.md5(spk.encode()).hexdigest(),16)%100
    return 'train' if h<70 else 'dev' if h<85 else 'test'
def bsd():
    sp={}
    for part in ['train','dev','test']:
        for sc in json.load(open(f'{D}/bsd/{part}.json')):
            for u in sc['conversation']: sp[u['ja_wav']]=(part,u['ja_spkid'])
    cnt={}
    with tarfile.open(f'{D}/bsd/wav.tar.gz','r|gz') as t:
        for m in t:
            b=os.path.basename(m.name)
            if b not in sp: continue
            part,spk=sp[b]
            if cnt.get(spk,0)>=PER_SPK: continue
            cnt[spk]=cnt.get(spk,0)+1
            x,sr=sf.read(io.BytesIO(t.extractfile(m).read()),dtype='float32'); yield ('ja',part,spk,b[:-4],x,sr)
def vivos():
    cnt={}
    with tarfile.open(f'{D}/vivos/vivos.tar.gz','r|gz') as t:
        for m in t:
            if not m.name.endswith('.wav'): continue
            parts=m.name.split('/'); spk=parts[-2]; part='train' if '/train/' in m.name else 'test'
            if part=='test': part='dev' if int(hashlib.md5(spk.encode()).hexdigest(),16)%2 else 'test'
            if cnt.get(spk,0)>=PER_SPK: continue
            cnt[spk]=cnt.get(spk,0)+1
            x,sr=sf.read(io.BytesIO(t.extractfile(m).read()),dtype='float32'); yield ('vi',part,'vi'+spk,parts[-1][:-4],x,sr)
def slr():
    who={l.split('\t')[0]:l.split('\t')[1] for l in open(f'{D}/slr54/utt_spk_text.tsv',encoding='utf8')}
    cnt={}
    for z in sorted(f for f in os.listdir(f'{D}/slr54') if f.endswith('.zip')):
        with zipfile.ZipFile(f'{D}/slr54/{z}') as zf:
            for n in zf.namelist():
                if not n.endswith('.flac'): continue
                uid=os.path.basename(n)[:-5]; spk=who.get(uid)
                if spk is None or cnt.get(spk,0)>=PER_SPK: continue
                cnt[spk]=cnt.get(spk,0)+1
                x,sr=sf.read(io.BytesIO(zf.read(n)),dtype='float32'); yield ('ne',split_of(spk),'ne'+spk,uid,x,sr)
if __name__=='__main__':
    src={'ja':bsd,'vi':vivos,'ne':slr}[sys.argv[1]]
    with ProcessPoolExecutor(4) as ex, open(f'{D}/manifest_{sys.argv[1]}.tsv','w') as f:
        pend=[]
        for job in src():
            pend.append(ex.submit(save,job))
            if len(pend)>=64:
                for p in pend[:32]:
                    r=p.result()
                    if r: f.write(r+'\n')
                pend=pend[32:]
        for p in pend:
            r=p.result()
            if r: f.write(r+'\n')
    print('done',sys.argv[1])
