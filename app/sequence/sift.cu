// Compare COLMAP uint8 SIFT descriptors exactly using unsigned dot products.
// 64x64 descriptor pairs per block. No neural networks and no external CUDA headers.
__device__ __forceinline__ unsigned dot4(unsigned a,unsigned b,unsigned sum) {
   unsigned r;
   asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a),"r"(b),"r"(sum));
   return r;
}
extern "C" __global__ void score(const unsigned *A,const unsigned *B,int n,int m, int *R,int *S){
   __shared__ unsigned ta[64][33],tb[64][33];
   __shared__ int d[64][65];
   int x=threadIdx.x,y=threadIdx.y,t=x+16*y,oa=blockIdx.x*64,ob=blockIdx.y*64;
   #pragma unroll
   for(int k=0;k<8;k++){
     int i=(t>>5)+8*k,j=t&31;
     ta[i][j]=(oa+i<n)?A[(oa+i)*32+j]:0;
     tb[i][j]=(ob+i<m)?B[(ob+i)*32+j]:0;
   }
   __syncthreads();
   unsigned c[4][4]={};
   #pragma unroll 8
   for(int k=0;k<32;k++){
      unsigned aa[4],bb[4];
      #pragma unroll
      for(int i=0;i<4;i++){
        aa[i]=ta[y+i*16][k];bb[i]=tb[x+i*16][k];
      }
      #pragma unroll
      for(int i=0;i<4;i++)
        #pragma unroll
        for(int j=0;j<4;j++) c[i][j]=dot4(aa[i],bb[j],c[i][j]);
   }
   #pragma unroll
   for(int i=0;i<4;i++)
     #pragma unroll
     for(int j=0;j<4;j++) d[y+i*16][x+j*16]=c[i][j];
   __syncthreads();
   if(t<128){
     int i=t%64,a=-1,b=-1,idx=-1;
     #pragma unroll 8
     for(int k=0;k<64;k++){
       int v=(t<64)?d[i][k]:d[k][i];
       if(v>a){b=a;a=v;idx=k;} else b=max(b,v);
     }
     if(t<64 && oa+i<n){
       int off=3*(blockIdx.y*n+oa+i);
       R[off]=a;R[off+1]=b;R[off+2]=idx+ob;
     }
     if(t>=64 && ob+i<m){
       int off=3*(blockIdx.x*m+ob+i);
       S[off]=a;S[off+1]=b;S[off+2]=idx+oa;
     }
   }
}
extern "C" __global__ void top2(const int *X,int n,int tiles,int *out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int a=-1,b=-1,idx=-1;
    for(int j=0;j<tiles;j++){
       int off=(j*n+i)*3;
       int v=X[off];
       if(v>a){b=max(a,X[off+1]);a=v;idx=X[off+2];}
       else b=max(b,v);
    }
    float angle=acosf(fminf(1.0f,a/262144.0f));
    float second=acosf(fminf(1.0f,b/262144.0f));
    out[i]=angle<0.7f && angle<0.8f*second ? idx:-1;
}
