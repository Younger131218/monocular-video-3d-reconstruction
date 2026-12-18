// Plane-sweep stereo with 4 source views per reference, at 1/2 image size.
// This code uses CUDA intrinsics only. Image stacks are row-major.
__device__ __forceinline__ float bilinear(const unsigned char *im,int w,float x,float y) {
    int a=int(x),b=int(y);float u=x-a,v=y-b;
    const unsigned char *p=im+a+b*w;
    return (1-v)*((1-u)*p[0]+u*p[1])+v*((1-u)*p[w]+u*p[w+1]);
}
extern "C" __global__ void cost(const unsigned char* imgs, const float* mat, int w, int h,int ref, float lo,float step,unsigned char *stack) {
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    int k=blockIdx.z; if(x>=w||y>=h)return;
    float inv=lo+k*step;
    int size=w*h,idx=x+y*w;
    float gray=imgs[ref*size+idx],a=96,b=96,c=96;
    #pragma unroll
    for(int j=0;j<4;j++){
        const float* p=mat+13*j;
        float d=p[8]*x+p[9]*y+p[10]+p[11]*inv;
        float u=__fdividef(p[0]*x+p[1]*y+p[2]+p[3]*inv,d);
        float v=__fdividef(p[4]*x+p[5]*y+p[6]+p[7]*inv,d);
        if(d>0.05f&&u>=0&&v>=0&&u<w-1&&v<h-1){
            float e=fabsf(gray-bilinear(imgs+int(p[12])*size,w,u,v));
            float l=fminf(a,e),q=fmaxf(a,e);
            a=l;c=fminf(c,fmaxf(b,q));b=fminf(q,b);
        }
    }
    stack[k*size+idx]=(unsigned char)fminf(255.f,a+b+.44f*c);
}
extern "C" __global__ void average(const unsigned char *in,unsigned char *out,int w,int h){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,k=blockIdx.z;
    if(x>=w||y>=h)return;
    int base=(k*h+y)*w,small=0,large=0;
    #pragma unroll
    for(int j=-5;j<=5;j++){
        int z=in[base+max(0,min(w-1,x+j))];large+=z;
        if(j>=-2&&j<=2)small+=z;
    }
    out[base+x]=(unsigned char)((large*4+small*5+34)/69);
}
extern "C" __global__ void choose(const unsigned char *in,float *depth,int w,int h,int levels,int ref,float lo,float step){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int best=999999,pre=best,pos=0,prev=best,next=best;
    for(int k=0;k<levels;k++){
        int small=0,large=0;
        #pragma unroll
        for(int i=-5;i<=5;i++){
            int e=in[(k*h+max(0,min(h-1,y+i)))*w+x];large+=e;
            if(i>=-2&&i<=2)small+=e;
        }
        int s=large*4+small*5;
        if(pos==k-1)next=s;
        if(s<best){prev=pre;best=s;pos=k;}
        pre=s;
    }
    float offset=0.5f*(prev-next)/fmaxf(1,prev+next-2*best);
    float z=(pos==0||pos==levels-1||best>68*74)?0:1.f/(lo+step*(pos+offset));
    depth[(ref*h+y)*w+x]=z;
}
extern "C" __global__ void agree(const float *depth,const float *mat,float *clean,int w,int h,int ref,int n,float tol,int required){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=w||y>=h)return;
    int size=w*h,idx=ref*size+y*w+x;float z=depth[idx];clean[idx]=0;
    if(z<=0)return;
    float sum=0;int count=0;
    for(int j=0;j<n;j++){
        const float *p=mat+13*j;
        float gain=p[8]*x+p[9]*y+p[10],d=gain*z+p[11];
        if(d<=0||gain<.25f)continue;
        float u=__fdividef((p[0]*x+p[1]*y+p[2])*z+p[3],d);
        float v=__fdividef((p[4]*x+p[5]*y+p[6])*z+p[7],d);
        if(u<0||v<0||u>=w-1||v>=h-1)continue;
        int q=int(p[12])*size+int(v+0.5f)*w+int(u+0.5f);
        float obs=depth[q];
        if(obs>0&&fabsf(d-obs)<fmaxf(.036f*d,tol)){
            count++;sum+=(obs-p[11])/gain;
        }
    }
    if(count>=required)clean[idx]=(sum+z*2)/(2+count);
}


// Bridge bounded holes in inverse depth. Never grow a surface from a single edge.
// A short chord may span texture variation. Longer chords require agreement on
// brightness and at least two independent directions. Input is immutable.
extern "C" __global__ void bridge(const float *src, const unsigned char *grey, float *dst, int w,int h, int n){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y,view=blockIdx.z;
    if(x>=w || y>=h || view>=n)return;
    int i=(view*h+y)*w+x;
    float z=src[i];dst[i]=z;
    if(z>0)return;
    const int dx[8]={1,0,1,1,2,2,1,1};
    const int dy[8]={0,1,1,-1,1,-1,2,-2};
    float nearest=1e20f,candidates[8],costs[8],seed=0;
    int num=0;
    for(int k=0;k<8;k++){
        int d=dx[k]+w*dy[k],l=0,r=0;
        int limit=k<2?36:k<4?24:15;
        for(int a=1;a<=limit;a++){
            if(x-a*dx[k]<0||y-a*dy[k]<0||y-a*dy[k]>=h)break;
            if(src[i-a*d]>0){l=a;break;}
        }
        if(!l)continue;
        for(int a=1;a<=limit;a++){
            if(x+a*dx[k]>=w||y+a*dy[k]<0||y+a*dy[k]>=h)break;
            if(src[i+a*d]>0){r=a;break;}
        }
        if(!r)continue;
        float left=src[i-l*d],right=src[i+r*d];
        float length=(l+r)*(k<2?1.f:k<4?1.4142f:2.236f);
        float delta=fabsf(left-right)/fminf(left,right);
        if(delta>fminf(.155f,.042f+.003f*length))continue;
        float contrast=fabsf(float(grey[i])-grey[i-l*d])+fabsf(float(grey[i])-grey[i+r*d]);
        if(length>13.f && contrast>52.f)continue;
        float estimate=(l+r)/(r/left+l/right);
        float cost=length*(1.f+delta*10)+.15f*contrast;
        if(cost<nearest){seed=estimate;nearest=cost;}
        candidates[num]=estimate;costs[num++]=cost;
    }
    if(num==0)return;
    float v=0,weights=0;
    int ok=0;
    for(int k=0;k<num;k++){
        if(fabsf(candidates[k]-seed)<.05f*seed){
            float wt=1.f/(1.f+costs[k]);
            v+=candidates[k]*wt;weights+=wt;ok++;
        }
    }
    if(ok>=2 || (ok==1 && nearest<10))dst[i]=v/weights;
}
