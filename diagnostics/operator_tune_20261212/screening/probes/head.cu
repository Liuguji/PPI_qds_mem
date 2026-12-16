// Each CTA loads one complete slab from O4 and the reusable weight eta2.
// Keep the K iteration ascending and the t4 -> t5 epilogues separate.
#include <cuda_runtime.h>

template<int N, int X, int Y, int U, bool EDGE, bool ADD3>
__global__ void tile(const float *__restrict__ o4, const float *__restrict__ w,
                     const float *__restrict__ t2, const float *__restrict__ t3, float *__restrict__ dst) {
    constexpr int R = (N + Y - 1 - EDGE) / Y;
    constexpr int C = (N + X - 1 - EDGE) / X;
    constexpr int T = X * Y;
    constexpr int NN = N * N;
    static_assert(!EDGE || (T>=N && R*Y==N-1 && C*X==N-1), "expect one residual row/col");
    int tid = threadIdx.x, tx = tid%X, ty = tid/X;
    int site=blockIdx.x/NN, ab=blockIdx.x % NN;
    int base = blockIdx.x * NN;
    int trans = (site*NN + ab/N + (ab%N)*N)*NN - base;
    __shared__ float m[NN], e[NN];
    #pragma unroll
    for (int j=0; j<NN; j+=T) {
        int k = j+tid;
        if (k<NN) {
            m[k] = o4[ab*NN+k];
            e[k] = w[site*NN+k];
        }
    }
    __syncthreads();
    float val[R][C], last_r = 0.0f, last_c = 0.0f;
    auto combine = [&](int idx, float left, float right) {
        float z = __fadd_rn(__fsub_rn(left,right), t2[idx+trans]);
        return ADD3 ? __fsub_rn(z,t3[idx]) : z;
    };
    #pragma unroll
    for (int pass=0; pass<2; ++pass) {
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
                    if (pass==0) val[i][j] = acc[i][j];
                    else dst[p] = combine(p,val[i][j],acc[i][j]);
                }
            }
        }
        if (EDGE && tid<N) {
            int r=base+(N-1)*N+tid, c=base+tid*N+(N-1);
            if (pass==0) {
                last_r = row;
                if (tid<N-1) last_c = col;
            } else {
                dst[r] = combine(r,last_r,row);
                if (tid<N-1) dst[c] = combine(c,last_c,col);
            }
        }
    }
}


#define TILE(U,P) tile<49,8,8,U,true,P><<<slabs,64,0,stream>>>(x,w,t2,t3,d)
extern "C" int head(int id, int slabs, const float* x,const float* w,
                       const float* t2,const float* t3,float* d, cudaStream_t stream) {
    switch (id) {
        case 0: TILE(7,false); break;
        case 1: TILE(7,true); break;
        case 2: TILE(49,false); break;
        case 3: TILE(49,true); break;
        case 4: TILE(1,false); break;
        case 5: TILE(1,true); break;
        default: return 1;
    }
    return (int)cudaGetLastError();
}
