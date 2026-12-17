from dense import *
idx=[0,18,32,52,81,130,170,204,211,229,237,254]
rows=[]
for i in idx[:8]:
 z=np.load(dest/f'{i:03}.npz')['z']
 im=img(i)[0]
 zz=cv.applyColorMap(np.clip(255/np.maximum(.001,z)/2,0,255).astype('uint8'),cv.COLORMAP_TURBO)
 zz[z==0]=0
 rows.append(cv.resize(np.hstack([cv.cvtColor(im,cv.COLOR_GRAY2BGR),zz]),(380,338)))
cv.imwrite('z.jpg',np.vstack([np.hstack(rows[r:r+2]) for r in range(0,len(rows),2)]))
p=np.load('sparse.npz')['P']
for k in range(3):
 keep=(np.abs(p[:,0])<7)&(np.abs(p[:,1])<2)&(p[:,2]>-.06)&(p[:,2]<2)
 n,b=np.histogram(p[keep,k],bins=np.arange([-7,-2,-.1][k],[7,2,2][k],.02))
 print(k,[(round(float(b[j]),2),int(n[j])) for j in np.argsort(-n)[:12]])
