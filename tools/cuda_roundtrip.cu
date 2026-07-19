// CUDA decision-point roundtrip microbench — the CUDA anchor for the
// browser/native roundtrip comparison (results/2026-07-15-roundtrip-
// microbench.md, addendum 2026-07-18).
//
// Symmetric bracket to the browser microbench: host-side clock around
// {trivial kernel launch; cudaDeviceSynchronize; 4-byte D2H copy} — the
// time from "host decides it needs a GPU-produced value" to "value usable
// for a host-side branch", with trivial GPU work isolating the protocol
// floor.
//
// Build (WSL2, gcc-11 header clash workaround):
//   nvcc -O2 -arch=sm_86 -allow-unsupported-compiler -ccbin g++-12 \
//        cuda_roundtrip.cu -o cuda_roundtrip
// Result on RTX 3060 Laptop / WSL2 / nvcc 12.6: p50=41.3us p10=37.6 p90=59.1
#include <cstdio>
#include <ctime>
#include <algorithm>
#include <vector>

__global__ void trivial(unsigned* p) { *p = 42u; }

static double us_now() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

int main() {
    unsigned *d, h;
    cudaMalloc(&d, 4);
    for (int i = 0; i < 50; i++) { trivial<<<1,1>>>(d); cudaDeviceSynchronize(); }
    std::vector<double> s;
    for (int i = 0; i < 1000; i++) {
        double t0 = us_now();
        trivial<<<1,1>>>(d);
        cudaDeviceSynchronize();
        cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost);
        s.push_back(us_now() - t0);
    }
    std::sort(s.begin(), s.end());
    printf("CUDA decision-point roundtrip (launch+sync+4B D2H), N=1000\n");
    printf("p50=%.1fus p10=%.1fus p90=%.1fus\n", s[500], s[100], s[900]);
    return 0;
}
