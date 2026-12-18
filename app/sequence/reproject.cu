// Rasterise one pinhole camera at a time. Encode the closest positive z and
// triangle id together so a tie never pairs one face with another face's z.
typedef unsigned long long Pixel;
typedef unsigned char Byte;
__device__ inline float cross2(float x,float y,float X,float Y){return x*Y-y*X;}
__device__ inline float dot34(const float *p,const float *v){
    return p[0]*v[0]+p[1]*v[1]+p[2]*v[2]+p[3];
}
extern "C" __global__ void project(const float *v,const float *camera,float *xy,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float *a=v+3*i;
    float z=dot34(camera+8,a);
    float *p=xy+3*i;
    p[2]=z;
    if(z<=0)return;
    p[0]=camera[12]*dot34(camera,a)/z+camera[13];
    p[1]=camera[12]*dot34(camera+4,a)/z+camera[14];
}
extern "C" __global__ void raster(const float *xy,const int *tri,Pixel *pix,int w,int h,int nf){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=nf)return;
    const int *f=tri+3*i;
    const float *a=xy+3*f[0],*b=xy+3*f[1],*c=xy+3*f[2];
    if(a[2]<1.e-7f||b[2]<1.e-7f||c[2]<1.e-7f)return;
    int x0=__float2int_ru(fmaxf(0,fminf(a[0],fminf(b[0],c[0]))));
    int y0=__float2int_ru(fmaxf(0,fminf(a[1],fminf(b[1],c[1]))));
    int x1=__float2int_rd(fminf(w-1,fmaxf(a[0],fmaxf(b[0],c[0]))));
    int y1=__float2int_rd(fminf(h-1,fmaxf(a[1],fmaxf(b[1],c[1]))));
    if(x0>x1||y0>y1||x0<0||y0<0)return;
    float u=b[0]-a[0],v=b[1]-a[1],U=c[0]-a[0],V=c[1]-a[1];
    float det=cross2(u,v,U,V);
    if(fabsf(det)<1.e-8f)return;
    float id=1.f/det;
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
        float xq=x-a[0],yq=y-a[1];
        float j=cross2(xq,yq,U,V)*id,k=cross2(u,v,xq,yq)*id;
        if(j<0.f||k<0.f||j+k>1.f)continue;
        float z=1.f/((1.f-j-k)/a[2]+j/b[2]+k/c[2]);
        Pixel item=(Pixel(__float_as_uint(z))<<32)|unsigned(i);
        atomicMin(pix+w*y+x,item);
    }
}
extern "C" __global__ void evidence(const Pixel *pix, const float *depth,int *votes,int n,float cell){
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=n||pix[p]==~Pixel(0))return;
    Pixel hit=pix[p];
    int j=int(unsigned(hit));float z=__uint_as_float(unsigned(hit>>32));
    float d=depth[p];
    int *a=votes+4*j;
    atomicAdd(a,1);
    if(d>0&&fabsf(z-d)<fmaxf(.057f*z,2.5f*cell))atomicAdd(a+1,1);
    if(d>z+fmaxf(4.2f*cell,.105f*z))atomicAdd(a+2,1);
    if(z<cell*19.f)atomicAdd(a+3,1);
}
extern "C" __global__ void tally(const int *votes, float *stats, int nf){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=nf)return;
    const int *c=votes+4*j;float *s=stats+8*j;
    if(c[0]<=0)return;
    s[0]+=c[0];s[1]+=c[1];s[2]+=c[2];s[3]+=c[3];
    s[4]+=1;s[5]+=float(c[1]>=.25f*c[0]);s[6]+=float(c[2]>=.38f*c[0]);
    s[7]=fmaxf(s[7],c[0]);
}
__device__ inline float sample(const Byte *a, int w, int x, int y, int k,float dx,float dy){
    int p=3*(y*w+x)+k;
    return (1-dy)*((1-dx)*a[p]+dx*a[p+3])+dy*((1-dx)*a[p+w*3]+dx*a[p+3+w*3]);
}
__device__ inline void addpixel(float *q,float wt,float a,float b,float c){
    atomicAdd(q,wt);atomicAdd(q+1,wt*a);atomicAdd(q+2,wt*b);atomicAdd(q+3,wt*c);
}
extern "C" __global__ void blend(const Pixel *pix,const float *xy,const int *faces,const float *uv,
    const float *cam,const Byte *frame,const Byte *atlas,const float *depth,float *correction,
    float *backup,int w,int h,int dw,int dh,float cell){
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=w*h||pix[index]==~Pixel(0))return;
    const Pixel item=pix[index];int i=int(unsigned(item)),x=index%w,y=index/w;
    float z=__uint_as_float(unsigned(item>>32));
    float X=x-cam[13],Y=y-cam[14],k=cam[15]*(X*X+Y*Y)/(cam[12]*cam[12]);
    float fx=x+X*k,fy=y+Y*k;
    if(!(fx>=0&&fy>=0&&fx<w-1&&fy<h-1))return;
    int ix=int(fx),iy=int(fy);
    float col[3];
    for(int t=0;t<3;t++)col[t]=sample(frame,w,ix,iy,t,fx-ix,fy-iy);
    float dep=depth[min(dh-1,int((y+.5f)*dh/h))*dw+min(dw-1,int((x+.5f)*dw/w))];
    float err=fabsf(dep-z)/fmaxf(z,cell*22);
    float wt=dep<=0?.48f:err<.06f?1.f:err<.12f?.66f:.28f;
    const int *f=faces+3*i;
    const float *a=xy+3*f[0],*b=xy+3*f[1],*c=xy+3*f[2];
    const float *tex=uv+6*i;
    float u=b[0]-a[0],v=b[1]-a[1],U=c[0]-a[0],V=c[1]-a[1];
    float id=1.f/cross2(u,v,U,V);
    float j=cross2(x-a[0],y-a[1],U,V)*id*z/b[2],l=cross2(u,v,x-a[0],y-a[1])*id*z/c[2];
    float r=1.f-j-l;
    if(tex[0]<0){
        float norm=wt*fminf(1.f,50.f*fabsf(id));
        addpixel(backup+4*f[0],r*norm,col[2],col[1],col[0]);
        addpixel(backup+4*f[1],j*norm,col[2],col[1],col[0]);
        addpixel(backup+4*f[2],l*norm,col[2],col[1],col[0]);
        return;
    }
    float sx=tex[0]*r+tex[2]*j+tex[4]*l-.5f,sy=tex[1]*r+tex[3]*j+tex[5]*l-.5f;
    if(!(sx>=0&&sy>=0&&sx<4095.f&&sy<4095.f))return;
    int tx=int(sx),ty=int(sy);float dx=sx-tx,dy=sy-ty;
    float diff[3],e=0;
    for(int t=0;t<3;t++){diff[t]=col[t]-sample(atlas,4096,tx,ty,t,dx,dy);e+=fabsf(diff[t]);}
    wt*=1.f/sqrtf(1.f+(e/121.f)*(e/121.f));
    for(int p=0;p<2;p++)for(int q=0;q<2;q++){
        float weight=wt*(p?dx:1.f-dx)*(q?dy:1.f-dy);
        addpixel(correction+4*((ty+q)*4096+tx+p),weight,diff[0],diff[1],diff[2]);
    }
}
extern "C" __global__ void finish(const float *correction,Byte *atlas, int n,float strength){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=n)return;
    const float *c=correction+4*j;
    if(c[0]<.08f)return;
    float factor=strength/(.60f+c[0]);
    for(int k=0;k<3;k++){
        float val=atlas[3*j+k]+fmaxf(-48.f,fminf(48.f,c[k+1]*factor));
        atlas[3*j+k]=__float2uint_rn(fmaxf(0.f,fminf(255.f,val)));
    }
}
