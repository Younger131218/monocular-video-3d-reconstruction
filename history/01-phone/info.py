from match import *
ordered=sorted(Path('pairs').glob('*.npz'))
P=[];M=[];FF=[]
for file in ordered:
    i,j=map(int,file.stem.split('_'))
    if j-i!=2 or i%2:continue
    with np.load(file) as v:
        P.append((i,j));M.append(v['meta']);FF.append(v['F'])
M=np.stack(M)
print('quantiles',np.percentile(M,[0,1,10,25,50,75,90,99,100],axis=0))
print('problem',[(i,round(i*.4,1),int(n),int(r),round(mo)) for (i,j),(n,r,mo,s) in zip(P,M) if n<140 or mo>300 or s<.5])
F=np.stack(FF)
def cal(f):
    K=np.array([[f,0,360],[0,f,640],[0,0,1]])
    E=K.T@F@K
    s=np.linalg.svd(E,compute_uv=False)
    return (s[:,0]-s[:,1])/np.maximum(1e-12,s[:,0])
foc=np.arange(310,1600,5)
err=np.stack([cal(f) for f in foc])
g=foc[err.argmin(0)]
print('focal',np.percentile(g,[5,10,20,25,50,75,90,95]),foc[np.argmin(np.median(err,1))])
for k in range(0,len(P),40):print(k,np.round(np.percentile(g[k:k+40],[25,50,75])),np.median(M[k:k+40],0))
for f in range(450,1250,50):print(f,np.percentile(cal(f),[25,50,75]))
