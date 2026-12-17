from dense import setup,ThreadPoolExecutor,time,np,cv,Path,sys,lru_cache
P=np.load('allposes.npz');R,C,names=[P[a] for a in ['R','C','names']]
w,h,k,m=setup(405)
out=Path('high');out.mkdir(exist_ok=True)
def near(i):
 # prefer distributed, short baselines
 idx=np.arange(len(names))
 r=C-C[i]
 b=np.linalg.norm(r,axis=-1)
 axis=np.abs(r@R[i,2])/np.maximum(b,1e-4)
 dot=R[:,2]@R[i,2]
 sc=np.exp(-np.abs(np.log(np.maximum(b,.001)/.135))*.96 - np.abs(idx-i)*.22-(1-dot)*8-axis*.36)
 sc[i]=0
 sel=[]
 for a in range(4):
    j=sc.argmax();sel.append(int(j))
    sc*=np.where((idx-i)*(j-i)>0,.54,1.);sc[j]=0
 return sel
@lru_cache(55)
def img(i):
 src=cv.imread('pool/'+names[i],0)
 src=cv.GaussianBlur(src,(3,3),.70)
 im=cv.remap(src,*m,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
 q=im.astype('f')
 diff=q-cv.blur(q,(9,9));var=cv.blur(diff*diff,(7,7))
 norm=(95+diff*(39/np.sqrt(var+49))+q*.25).clip(17,241).astype('uint8')
 return im,norm
def estimate(i):
 f=out/f'{i:03}.npz'
 if f.exists():return
 a,g=img(i)
 stack=[]
 for j in near(i):
    B=k@R[j]@R[i].T@np.linalg.inv(k)
    v=k@R[j]@(C[i]-C[j])
    stack.append((B,B[:,2].copy(),v,img(j)[1]))
 levels=np.r_[np.arange(.19,1.5,.019),np.arange(1.51,2.65,.027),np.arange(2.68,4.10,.043)].astype('f')
 best=np.full((h,w),255,'uint8')
 win=np.zeros((h,w),'uint8');prev=best;ff=best.copy();bb=best.copy()
 # keep the best two supports and a wide-window term for slowly varying surfaces
 for n,iv in enumerate(levels):
    vals=[]
    for B,t,v,im in stack:
        B[:,2]=t+iv*v
        pix=cv.warpPerspective(im,B,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
        vals.append(cv.blur(cv.absdiff(g,pix),(5,5)))
    a1=cv.min(vals[0],vals[1]);a2=cv.max(vals[0],vals[1]);b1=cv.min(vals[2],vals[3]);b2=cv.max(vals[2],vals[3])
    cand=cv.add(cv.min(a1,b1),cv.min(cv.max(a1,b1),cv.min(a2,b2)))
    cost=cv.addWeighted(cand,.68,cv.blur(cand,(11,11)),.32,0)
    if n:cv.copyTo(cost,cv.compare(win,n-1,cv.CMP_EQ),ff)
    mask=cv.compare(cost,best,cv.CMP_LT)
    cv.copyTo(prev,mask,bb)
    cv.copyTo(cost,mask,best)
    cv.copyTo(np.full_like(win,n),mask,win)
    prev=cost
 lo=best.astype('f');j=win.clip(1,len(levels)-2)
 fm=bb.astype('f')-lo;fp=ff.astype('f')-lo
 delta=(fm-fp)*.5/np.maximum(1.,fm+fp)
 inv=levels[j]+delta*(levels[j+1]-levels[j-1])*.5
 tex=cv.blur(cv.absdiff(g,cv.blur(g,(7,7))),(5,5))
 d=1./inv;d[(win==0)|(win>=len(levels)-1)|(lo>64)|(tex<2)]=0
 np.savez(f,z=d,cost=best)
def choose():
 sel=[0]
 for i in range(1,len(names)):
    if np.linalg.norm(C[i]-C[sel[-1]])>.127 or R[i,2]@R[sel[-1],2]<.987 or i-sel[-1]>=3:sel.append(i)
 return sel
if __name__=='__main__':
 t=time.perf_counter()
 sel=choose();np.save('highkeys.npy',np.array(sel))
 print(len(sel),flush=True)
 with ThreadPoolExecutor(8) as tp:
    for i,_ in enumerate(tp.map(estimate,sel)):
        if i%40==39:print(i+1,round(time.perf_counter()-t,1),flush=True)
 print('seconds',time.perf_counter()-t)
