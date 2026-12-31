#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#include "baselines.cuh"


// Average time per call in microseconds using CUDA events
template <typename F>
float time_us(F launch, int iters) {
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < 10; ++i) launch();  // warm-up
    CUDA_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return ms * 1000.0f / iters;
}

static void read_bin(const char* path, float* dst, size_t count) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(dst, sizeof(float), count, f) != count) {
        fprintf(stderr, "Short read on %s\n", path);
        exit(1);
    }
    fclose(f);
}

static void write_bin(const char* path, const float* src, size_t count) {
    FILE* f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    if (fwrite(src, sizeof(float), count, f) != count) {
        fprintf(stderr, "Short write on %s\n", path);
        exit(1);
    }
    fclose(f);
}

// Usage:
//   Benchmark: ./fused N C H W [iters=200] [block=256]
//   Verify:    ./fused --verify N C H W x.bin b.bin out_base.bin out_fused.bin [block=256]
int main(int argc, char** argv) {
    bool verify_mode = (argc >= 2 && strcmp(argv[1], "--verify") == 0);
    int argi = verify_mode ? 2 : 1;

    if (argc < argi + 4) {
        fprintf(stderr, "Usage: %s [--verify] N C H W ...\n", argv[0]);
        return 1;
    }

    int N = atoi(argv[argi]);
    int C = atoi(argv[argi + 1]);
    int H = atoi(argv[argi + 2]);
    int W = atoi(argv[argi + 3]);
    int hw = H * W;
    int n = N * C * hw;
    size_t bytes_x = (size_t)n * sizeof(float);
    size_t bytes_b = (size_t)C * sizeof(float);

    int iters = 200;
    int block = 256;
    if (verify_mode) {
        if (argc < argi + 8) {
            fprintf(stderr, "Missing file args for --verify\n");
            return 1;
        }
        if (argc >= argi + 9) block = atoi(argv[argi + 8]);
    } else {
        if (argc >= argi + 5) iters = atoi(argv[argi + 4]);
        if (argc >= argi + 6) block = atoi(argv[argi + 5]);
    }
    int grid = (n + block - 1) / block;

    std::vector<float> hx(n), hb(C), hbase(n), hfused(n);
    if (verify_mode) {
        read_bin(argv[argi + 4], hx.data(), n);
        read_bin(argv[argi + 5], hb.data(), C);
    } else {
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        for (int i = 0; i < n; ++i) hx[i] = dist(rng);
        for (int i = 0; i < C; ++i) hb[i] = dist(rng);
    }

    float *dx, *db, *dtmp, *dbase, *dfused;
    CUDA_CHECK(cudaMalloc(&dx, bytes_x));
    CUDA_CHECK(cudaMalloc(&db, bytes_b));
    CUDA_CHECK(cudaMalloc(&dtmp, bytes_x));
    CUDA_CHECK(cudaMalloc(&dbase, bytes_x));
    CUDA_CHECK(cudaMalloc(&dfused, bytes_x));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), bytes_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb.data(), bytes_b, cudaMemcpyHostToDevice));

    auto run_base = [&]() {
        add_bias<<<grid, block>>>(dx, db, dtmp, n, hw, C);
        relu<<<grid, block>>>(dtmp, dbase, n);
    };
    auto run_fused = [&]() {
        bias_relu<<<grid, block>>>(dx, db, dfused, n, hw, C);
    };

    if (verify_mode) {
        run_base();
        run_fused();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hbase.data(), dbase, bytes_x, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hfused.data(), dfused, bytes_x, cudaMemcpyDeviceToHost));
        write_bin(argv[argi + 6], hbase.data(), n);
        write_bin(argv[argi + 7], hfused.data(), n);
    } else {
        run_base();
        run_fused();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        // CPU check for exact match on sizes <= 16M elements
        if (n <= (1 << 24)) {
            CUDA_CHECK(cudaMemcpy(hbase.data(), dbase, bytes_x, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hfused.data(), dfused, bytes_x, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n; ++i) {
                float ref = fmaxf(hx[i] + hb[(i / hw) % C], 0.0f);
                if (hbase[i] != ref || hfused[i] != ref) {
                    fprintf(stderr, "MISMATCH at i=%d: ref=%f base=%f fused=%f\n",
                            i, ref, hbase[i], hfused[i]);
                    return 1;
                }
            }
        }

        float base_us = time_us(run_base, iters);
        float fused_us = time_us(run_fused, iters);
        float speedup = base_us / fused_us;
        // Effective bandwidth ignoring cached bias b:
        // baseline moves 4 floats/elem (16 B), fused moves 2 floats/elem (8 B)
        double base_gbps = (16.0 * n) / (base_us * 1e3);
        double fused_gbps = (8.0 * n) / (fused_us * 1e3);

        // total,N,C,H,W,block,base_us,fused_us,speedup,base_gbps,fused_gbps
        printf("%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.1f,%.1f\n",
               n, N, C, H, W, block, base_us, fused_us, speedup, base_gbps, fused_gbps);
    }

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(db));
    CUDA_CHECK(cudaFree(dtmp));
    CUDA_CHECK(cudaFree(dbase));
    CUDA_CHECK(cudaFree(dfused));
    return 0;
}
