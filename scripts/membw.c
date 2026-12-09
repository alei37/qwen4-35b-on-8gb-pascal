// CPU 内存流式读取带宽（AVX2，多线程），测 DDR4 实际读带宽
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <time.h>
#include <immintrin.h>

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

typedef struct { float *buf; size_t n; size_t stride; double out; } arg_t;

static void *worker(void *p){
    arg_t *a = p;
    __m256 acc = _mm256_setzero_ps();
    size_t end = a->n;
    // 每个线程只读自己的部分（不重叠），保证总读量 = 全数组
    for (size_t i = 0; i < end; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(a->buf + i));
    }
    float tmp[8]; _mm256_storeu_ps(tmp, acc);
    double s = 0; for (int k=0;k<8;k++) s += tmp[k];
    a->out = s;
    return NULL;
}

int main(int argc, char **argv){
    int nt = argc > 1 ? atoi(argv[1]) : 6;
    size_t gb = argc > 2 ? atoi(argv[2]) : 4;
    size_t n = gb * (size_t)(1u<<30) / sizeof(float);
    float *buf = aligned_alloc(64, n * sizeof(float));
    if (!buf) { perror("alloc"); return 1; }
    // 触摸一遍，确保 page 已分配
    memset(buf, 1, n * sizeof(float));
    pthread_t th[64]; arg_t ar[64];
    for (int r = 0; r < 3; r++) {
        double t0 = now();
        size_t per = n / nt;
        for (int i = 0; i < nt; i++) {
            ar[i].buf = buf + (size_t)i*per; ar[i].n = (per/8)*8; ar[i].stride = 0; ar[i].out = 0;
            pthread_create(&th[i], NULL, worker, &ar[i]);
        }
        double chk = 0;
        for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); chk += ar[i].out; }
        double dt = now() - t0;
        double gbs = (double)n * sizeof(float) / dt / 1e9;
        printf("  threads=%2d read=%.0f GiB time=%.3fs  bandwidth=%.2f GB/s  (chk=%.0f)\n", nt, (double)n*4/1e9*0.931, dt, gbs, chk);
    }
    free(buf);
    return 0;
}
