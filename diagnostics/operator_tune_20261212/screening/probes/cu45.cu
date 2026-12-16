// Each CTA loads one complete slab from O4 and the reusable weight eta2.
// Keep the K iteration ascending and the t4 -> t5 epilogues separate.
#include <cuda_runtime.h>

template<int N, int X, int Y, int U, bool EDGE, bool PAIR>
__global__ void tile(const float *__restrict__ o4, const float *__restrict__ w,
                     float *__restrict__ dst) {
    constexpr int R = (N + Y - 1 - EDGE) / Y;
    constexpr int C = (N + X - 1 - EDGE) / X;
    constexpr int T = X * Y;
    constexpr int NN = N * N;
    static_assert(!EDGE || (T>=N && R*Y==N-1 && C*X==N-1), "expect one residual row/col");
    int tid = threadIdx.x, tx = tid%X, ty = tid/X;
    int base = blockIdx.x * NN;
    __shared__ float m[NN], e[NN];
    #pragma unroll
    for (int j=0; j<NN; j+=T) {
        int k = j+tid;
        if (k<NN) {
            m[k] = o4[base+k];
            e[k] = w[k];
        }
    }
    __syncthreads();
    float val[R][C], last_r = 0.0f, last_c = 0.0f;
    #pragma unroll
    for (int pass=(PAIR ? 0 : 1); pass<2; ++pass) {
        const float *a = (pass ? e : m), *b = (pass ? m : e);
        float acc[R][C] = {}, row = 0.f, col = 0.f;
        #pragma unroll U
        for (int k=0; k<N; ++k) {
            float ar[R],bc[C];
            #pragma unroll
            for (int i=0;i<R;++i) {
                int r=ty+i*Y;
                ar[i]=a[(EDGE || r<N ? r : 0)*N+k];
            }
            #pragma unroll
            for (int j=0;j<C;++j) {
                int c=tx+j*X;
                bc[j]=b[k*N+(EDGE || c<N ? c : 0)];
            }
            #pragma unroll
            for (int i=0;i<R;++i) {
                #pragma unroll
                for (int j=0;j<C;++j)
                    acc[i][j] = __fmaf_rn(ar[i],bc[j],acc[i][j]);
            }
            if (EDGE) {
                int q = tid<N ? tid : 0;
                row = __fmaf_rn(a[(N-1)*N+k],b[k*N+q],row);
                col = __fmaf_rn(a[q*N+k],b[k*N+N-1],col);
            }
        }
        #pragma unroll
        for (int i=0;i<R;++i) {
            #pragma unroll
            for (int j=0;j<C;++j) {
                int r=ty+i*Y, c=tx+j*X, p=base+r*N+c;
                if (EDGE || (r<N && c<N)) {
                    if (pass==0) val[i][j] = __fsub_rn(dst[p],acc[i][j]);
                    else dst[p] = __fadd_rn(PAIR ? val[i][j] : dst[p],acc[i][j]);
                }
            }
        }
        if (EDGE && tid<N) {
            int r=base+(N-1)*N+tid, c=base+tid*N+(N-1);
            if (pass==0) {
                last_r = __fsub_rn(dst[r],row);
                if (tid<N-1) last_c = __fsub_rn(dst[c],col);
            } else {
                dst[r] = __fadd_rn(PAIR ? last_r : dst[r],row);
                if (tid<N-1) dst[c] = __fadd_rn(PAIR ? last_c : dst[c],col);
            }
        }
    }
}

#define LAUNCH(ID,X,Y,U,E) \
case ID: \
    if (pair) tile<49,X,Y,U,E,true><<<slabs,X*Y,0,stream>>>(x,w,d); \
    else tile<49,X,Y,U,E,false><<<slabs,X*Y,0,stream>>>(x,w,d); \
    break;

extern "C" int run(int id, int pair, int slabs, const float* x,
                   const float* w, float* d, cudaStream_t stream) {
    switch (id) {
        LAUNCH(0,8,8,7,true)
        LAUNCH(1,16,8,7,false)
        LAUNCH(2,8,8,7,false)
        LAUNCH(3,8,16,7,false)
        LAUNCH(4,16,6,7,true)
        LAUNCH(5,8,12,7,true)
        LAUNCH(6,8,8,49,true)
        LAUNCH(7,16,8,49,false)
        default: return 1;
    }
    return (int)cudaGetLastError();
}
