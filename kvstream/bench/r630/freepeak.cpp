// Is kv-stream's short memory peak real? The same trade without llama.cpp: hold A, free it, then allocate B.
// A sampler reads the card's used memory every 0.5 ms. If the peak reaches A+B although A was freed first,
// the driver reports (or releases) freed memory late. Usage: freepeak A_MIB B_MIB ROUNDS WAIT_MS
#include <hip/hip_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
static long used() {
    long v = 0; FILE * f = fopen("/sys/class/drm/card1/device/mem_info_vram_used", "r");
    if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); } return v >> 20;
}
static void ok(hipError_t e, const char * w) { if (e != hipSuccess) { printf("%s: %s\n", w, hipGetErrorString(e)); exit(1); } }
int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    const size_t A = atol(argv[1]), B = atol(argv[2]); const int rounds = atoi(argv[3]), wait = atoi(argv[4]);
    ok(hipSetDevice(0), "device"); void * t; ok(hipMalloc(&t, 1 << 20), "malloc"); ok(hipMemset(t, 0, 1 << 20), "memset");
    const long base = used(); std::atomic<long> peak{0}; std::atomic<bool> stop{false};
    std::thread s([&] { while (!stop) { long u = used(); if (u > peak) peak = u; std::this_thread::sleep_for(std::chrono::microseconds(500)); } });
    int over = 0; long worst = 0;
    for (int i = 0; i < rounds; i++) {
        void * a, * b; ok(hipMalloc(&a, A << 20), "malloc A"); ok(hipMemset(a, 1, A << 20), "memset A"); ok(hipDeviceSynchronize(), "sync");
        std::this_thread::sleep_for(std::chrono::milliseconds(50)); peak = 0;
        ok(hipFree(a), "free A"); if (wait) std::this_thread::sleep_for(std::chrono::milliseconds(wait));
        ok(hipMalloc(&b, B << 20), "malloc B"); ok(hipMemset(b, 1, B << 20), "memset B"); ok(hipDeviceSynchronize(), "sync");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const long p = peak - base; if (p > (long) B + 100) over++; if (p > worst) worst = p;
        ok(hipFree(b), "free B"); std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    stop = true; s.join();
    printf("A %zu B %zu wait %d ms: highest %ld MiB over the start, above B in %d of %d rounds\n", A, B, wait, worst, over, rounds);
}
