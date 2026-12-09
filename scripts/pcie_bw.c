// 直接链接 libcudart.so.12 测 H2D/D2H 带宽（不需要 CUDA toolkit / nvcc）
// 自己声明 CUDA Runtime C API 的原型
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern int cudaMalloc(void **, size_t);
extern int cudaFree(void *);
extern int cudaMemcpy(void *, const void *, size_t, int);
extern int cudaMemcpyAsync(void *, const void *, size_t, int, void *);
extern int cudaStreamCreate(void **);
extern int cudaStreamDestroy(void *);
extern int cudaStreamSynchronize(void *);
extern int cudaDeviceSynchronize(void);
extern int cudaGetDeviceProperties(void *, int);
extern const char *cudaGetErrorString(int);

#define H2D 1
#define D2H 2

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

int main(int argc, char **argv){
    size_t mb = argc > 1 ? atol(argv[1]) : 256;
    size_t n = mb << 20;
    void *d = NULL;
    int rc = cudaMalloc(&d, n);
    if (rc) { printf("cudaMalloc failed: %s\n", cudaGetErrorString(rc)); return 1; }
    void *h = malloc(n);
    memset(h, 1, n);

    printf("  buffer=%zu MiB\n", mb);
    // pageable H2D
    for (int r=0;r<3;r++){
        double t0=now();
        rc = cudaMemcpy(d, h, n, H2D);
        double dt=now()-t0;
        if (rc) { printf("  H2D failed: %s\n", cudaGetErrorString(rc)); break; }
        printf("  H2D pageable: %7.3f s  %6.2f GB/s\n", dt, (double)n/dt/1e9);
    }
    // D2H
    for (int r=0;r<3;r++){
        double t0=now();
        rc = cudaMemcpy(h, d, n, D2H);
        double dt=now()-t0;
        printf("  D2H pageable: %7.3f s  %6.2f GB/s\n", dt, (double)n/dt/1e9);
    }
    // 小块（模拟 expert 上传，2 MiB）
    size_t small = 2<<20; int iters = 200;
    double t0=now();
    for (int i=0;i<iters;i++) cudaMemcpy(d, h, small, H2D);
    double dt=now()-t0;
    printf("  2MiB x%d H2D: %.2f GB/s (小包开销)\n", iters, (double)small*iters/dt/1e9);

    free(h); cudaFree(d);
    return 0;
}
