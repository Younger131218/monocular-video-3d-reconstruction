from match import *
t=time.perf_counter();cv.setRNGSeed(15)
sel=set([0,820,821]);acc=0
for i in range(0,820,2):
 with np.load(pairpath(i,i+2)) as v:n,r,d,span=v['meta']
 acc+=d
 if acc>=60 or i+2-max(sel-{820,821})>=6 or n<270 or d>180:
    sel.add(i+2);acc=0
 if n<260 or d>=155:
    sel.update([i,i+1])
sel=sorted(sel)
Path('selected.json').write_text(json.dumps(sel))
print('keys',len(sel),flush=True)
pairs=set()
for t0,i in enumerate(sel):
 for j in sel[t0+1:t0+7]:
    if j-i<=26:pairs.add((i,j))
Path('local.json').write_text(json.dumps(sorted(pairs)))
print('local pairs',len(pairs),flush=True)
# retrieve cross-pass overlap by normalized matching on a visual word vocabulary
rng=np.random.default_rng(5200)
vocab=[]
for i in sel:
 x=read(i)[1];vocab.append(x[rng.integers(0,len(x),55)])
vocab=np.vstack(vocab)
index=cv.flann_Index(vocab,dict(algorithm=1,trees=4))
def words(i):
 a,d=read(i)
 z,ds=index.knnSearch(d[:2000],1,params=dict(checks=36))
 return np.bincount(z.ravel(),minlength=len(vocab)).astype('f')
with ThreadPoolExecutor(8) as pool:h=np.array(list(pool.map(words,sel)))
idf=np.log((len(sel)+1)/((h>0).sum(0)+1))
W=np.sqrt(h)*idf
W/=np.linalg.norm(W,axis=1,keepdims=True)
s=W@W.T
s=.65*s+.35*cv.GaussianBlur(s,(5,5),1)
np.save('sim.npy',s)
loop=set()
for k,i in enumerate(sel):
 found=[]
 for b in np.argsort(-s[k]):
    j=sel[b]
    if abs(j-i)<26 or any(abs(z-b)<=2 for z in found):continue
    found.append(b);loop.add(tuple(sorted([i,j])))
    if len(found)==5:break
Path('loop.json').write_text(json.dumps(sorted(loop)))
print('remote pairs',len(loop),time.perf_counter()-t,flush=True)
work(sorted(pairs|loop))
