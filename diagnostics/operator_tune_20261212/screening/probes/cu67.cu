// Experimental A/B harness only. 49 rows, no K padding, FP32 ascending FMA.
// The first 48 rows are partitioned evenly; a subset of lanes owns row 49.
#include <cuda_runtime.h>

template<int D, int X, int Y, int U, bool T7>
__global__ void outer(const float *__restrict__ o4, const float *__restrict__ eta,
                      float *__restrict__ dst) {
    constexpr int N=49, R=48/Y, C=D/X, T=X*Y;
    constexpr int P=T7 ? N*N*N : N*N;
    static_assert(48%Y==0 && D%X==0 && D<=T, "invalid layout");
    const int tid=threadIdx.x, tx=tid%X, ty=tid/X;
    const int base=blockIdx.y*(P*N);
    const int begin=blockIdx.x*D;
    __shared__ float w[N*N], tile[N*D];
    #pragma unroll
    for (int i=tid;i<N*N;i+=T) w[i]=eta[i];
    #pragma unroll
    for (int i=tid;i<N*D;i+=T) {
        int p=i/D,c=begin+i%D;
        tile[i]=(c<P) ? o4[base+p*P+c] : 0.f;
    }
    __syncthreads();
    float acc[R][C]={},last=0.f;
    #pragma unroll U
    for(int k=0;k<N;++k) {
        float a[R],b[C];
        #pragma unroll
        for (int i=0;i<R;++i) {
            int row=ty+i*Y;
            a[i]=w[T7 ? row*N+k : k*N+row];
        }
        #pragma unroll
        for (int j=0;j<C;++j) b[j]=tile[k*D+tx+j*X];
        #pragma unroll
        for (int i=0;i<R;++i) {
            #pragma unroll
            for (int j=0;j<C;++j)
                acc[i][j]=__fmaf_rn(a[i],b[j],acc[i][j]);
        }
        last=__fmaf_rn(w[T7 ? 48*N+k : k*N+48],tile[k*D+tid%D],last);
    }
    #pragma unroll
    for (int j=0;j<C;++j) {
        int col=begin+tx+j*X;
        if(col<P) {
            bool bd=(col/(N*N))!=(col%N);
            int c=(col/N)%N;
            #pragma unroll
            for (int i=0;i<R;++i) {
                int row=ty+i*Y, ofs=base+row*P+col;
                if(T7)
                    dst[ofs]=__fmul_rn(__fadd_rn(dst[ofs],acc[i][j]), float(bd && row!=c));
                else
                    dst[ofs]=__fsub_rn(dst[ofs],acc[i][j]);
            }
        }
    }
    int col=begin+tid;
    if(tid<D && col<P) {
        int ofs=base+48*P+col;
        if(T7) {
            bool keep=(col/(N*N))!=(col%N) && (col/N)%N!=48;
            dst[ofs]=__fmul_rn(__fadd_rn(dst[ofs],last),float(keep));
        } else
            dst[ofs]=__fsub_rn(dst[ofs],last);
    }
}

#define LAUNCH(ID,D,X,Y,U) \
case ID: { \
    dim3 grid((width+D-1)/D, batches); \
    if(t7) outer<D,X,Y,U,true><<<grid,X*Y,0,stream>>>(x,w,y); \
    else outer<D,X,Y,U,false><<<grid,X*Y,0,stream>>>(x,w,y); \
    break; \
}
extern "C" int run(int id,int t7,int b,const float* x,const float* w,float* y,cudaStream_t stream) {
    int width=t7 ? 49*49*49 : 49*49;
    int batches=t7 ? b : b*49;
    switch(id) {
        LAUNCH(0,64,16,8,7)
        LAUNCH(1,64,32,4,7)
        LAUNCH(2,64,16,6,7)
        LAUNCH(3,128,32,8,7)
        LAUNCH(4,128,16,8,7)
        LAUNCH(5,64,16,8,49)
        LAUNCH(6,64,32,8,7)
        LAUNCH(7,32,8,8,7)
        default:return 1;
    }
    return (int)cudaGetLastError();
}
