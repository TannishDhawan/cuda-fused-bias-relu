#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "baselines.cuh"
#include "kernels.cuh"

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

int main() {
    const int shapes[][4] = {{1,64,1,1},{1,64,4,4},{1,64,8,8},{1,64,14,14},{1,64,28,28},
        {1,64,56,56},{1,64,112,112},{1,64,224,224},{1,64,448,448},{4,64,448,448}};
    const char* names[] = {"empty","copy","add","relu","separate","fused","scalar2d","vec4"};
    const int max_n = 4*64*448*448, B = 256, TRIALS = 15;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> hx(max_n), hb(64);
    for (auto& v : hx) v = dist(rng);
    for (auto& v : hb) v = dist(rng);

    float *x, *b, *tmp, *out;
    CHECK(cudaMalloc(&x, max_n*sizeof(float)));
    CHECK(cudaMalloc(&b, 64*sizeof(float)));
    CHECK(cudaMalloc(&tmp, max_n*sizeof(float)));
    CHECK(cudaMalloc(&out, max_n*sizeof(float)));
    CHECK(cudaMemcpy(x, hx.data(), max_n*sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b, hb.data(), 64*sizeof(float), cudaMemcpyHostToDevice));

    // bring GPU clocks up before timing anything
    for (int i = 0; i < 300; ++i) bias_relu<<<(max_n+B-1)/B, B>>>(x, b, out, max_n, 448*448, 64);
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    printf("n,variant,median_us,p25_us,p75_us\n");

    for (auto& s : shapes) {
        int C = s[1], hw = s[2]*s[3], n = s[0]*C*hw, grid = (n+B-1)/B;
        long long nc = (long long)s[0]*C;
        auto run = [&](int v) {
            switch (v) {
                case 0: empty_k<<<1, 1>>>(); break;
                case 1: copy_k<<<grid, B>>>(x, out, n); break;
                case 2: add_bias<<<grid, B>>>(x, b, tmp, n, hw, C); break;
                case 3: relu<<<grid, B>>>(tmp, out, n); break;
                case 4: add_bias<<<grid, B>>>(x, b, tmp, n, hw, C);
                        relu<<<grid, B>>>(tmp, out, n); break;
                case 5: bias_relu<<<grid, B>>>(x, b, out, n, hw, C); break;
                case 6: bias_relu_scalar<<<bias_relu_grid(hw, nc), B>>>(x, b, out, hw, C, nc); break;
                case 7: bias_relu_vec4<<<bias_relu_grid(hw/4, nc), B>>>(x, b, out, hw/4, C, nc); break;
            }
        };
        run(2);  // fill tmp so relu-only has valid input
        int iters = std::max(20, std::min(1000, 100000000 / n));
        std::vector<float> t[8];
        std::vector<int> order = {0,1,2,3,4,5,6};
        if (hw % 4 == 0) order.push_back(7);  // float4 needs H*W % 4 == 0
        for (int r = 0; r < TRIALS; ++r) {
            std::shuffle(order.begin(), order.end(), rng);  // remove order bias
            for (int v : order) {
                for (int i = 0; i < 5; ++i) run(v);
                CHECK(cudaEventRecord(t0));
                for (int i = 0; i < iters; ++i) run(v);
                CHECK(cudaEventRecord(t1));
                CHECK(cudaEventSynchronize(t1));
                float ms; CHECK(cudaEventElapsedTime(&ms, t0, t1));
                t[v].push_back(ms*1000.0f/iters);
            }
        }
        CHECK(cudaGetLastError());
        for (int v = 0; v < 8; ++v) {
            if (t[v].empty()) continue;
            std::sort(t[v].begin(), t[v].end());
            printf("%d,%s,%.3f,%.3f,%.3f\n", n, names[v], t[v][7], t[v][3], t[v][11]);
        }
    }
}
