from base import *
p,f,n,c=load()
x,y,z=p.T
def grp(w,a=x,b=y,step=.2):
 for i in np.arange(a[w].min(),a[w].max(),step):
    g=w&(a>i)&(a<i+step)
    if g.sum()<30: continue
    print('%.2f'%i,g.sum(),np.round(np.percentile(b[g],[10,50,90]),4))
def mapphoto(color=True):
 import matplotlib
 matplotlib.use('Agg')
 from matplotlib import pyplot as plt
 fig,axs=plt.subplots(3,1,figsize=(20,13.4),gridspec_kw={'height_ratios':[3.3,2,2.1]})
 for a,flag in zip(axs,[0,1,2]):
    if flag==0:
        order=z.argsort();ii=order[z[order]<1.71]
        a.scatter(x[ii],y[ii],s=.73,c=c[ii]/255 if color else z[ii],cmap='turbo',vmin=-.01,vmax=.18,marker='s',linewidths=0)
        a.set_ylim(-.92,2.2)
    elif flag==1:
        ii=np.flatnonzero(y<-.53)
        a.scatter(x[ii],z[ii],s=.7,c=y[ii],cmap='turbo',vmin=-.83,vmax=-.58,linewidths=0)
        a.set_ylim(-.1,1.85)
    else:
        ii=np.flatnonzero((y>-.58)&(y<.49))
        a.scatter(x[ii],z[ii],s=.65,c=c[ii]/255,linewidths=0)
        a.set_ylim(-.1,1.85)
    a.set_xticks(np.arange(-6,6.5,.25))
    a.tick_params(labelsize=7)
    a.set_yticks(np.arange(-.8,2.21,.2))
    a.grid(lw=.33,alpha=.55);a.set_xlim(-6.02,6.45)
 fig.tight_layout();fig.savefig('atlas.png' if color else 'height.png',dpi=101)
if __name__=='__main__':
 mapphoto()
 mapphoto(False)
 print('ground')
 grp((z<.023)&(z>-.03)&(y>-.56),x,z,.5)
