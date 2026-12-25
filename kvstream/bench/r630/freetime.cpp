// How long until freed card memory is really back, and does HIP's own "free memory" show it? Usage: freetime MIB ROUNDS
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
static long used() { long v = 0; FILE * f = fopen("/sys/class/drm/card1/device/mem_info_vram_used", "r");
    if (f) { if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f); } return v >> 20; }
static long hfree() { size_t f = 0, t = 0; hipMemGetInfo(&f, &t); return (long) (f >> 20); }
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    using clk = std::chrono::steady_clock; const long A = atol(argv[1]); const int R = atoi(argv[2]);
    std::vector<double> ts, th; int never_h = 0;
    for (int i = 0; i < R; i++) {
        void * a; if (hipMalloc(&a, (size_t) A << 20) != hipSuccess) { puts("malloc failed"); return 1; }
        hipMemset(a, 1, (size_t) A << 20); hipDeviceSynchronize(); std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const long u0 = used(), h0 = hfree(); auto t0 = clk::now(); hipFree(a);
        double s = -1, h = -1; const double tf = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
        for (;;) { double t = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
            if (s < 0 && used() <= u0 - A * 7 / 8) s = t; if (h < 0 && hfree() >= h0 + A * 7 / 8) h = t;
            if ((s >= 0 && h >= 0) || t > 500) break; }
        if (i < 3) printf("  free call %.1f ms, card shows it after %.1f ms, HIP shows it after %.1f ms\n", tf, s, h);
        if (s >= 0) ts.push_back(s); if (h >= 0) th.push_back(h); else never_h++;
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
    auto p = [](std::vector<double> & v) { std::sort(v.begin(), v.end()); return v.empty() ? -1.0 : v.back(); };
    auto m = [](std::vector<double> & v) { return v.empty() ? -1.0 : v[v.size() / 2]; };
    double ps = p(ts), ph = p(th);
    printf("%ld MiB, %d rounds: card middle %.1f max %.1f ms (%zu seen), HIP middle %.1f max %.1f ms (%d never)\n", A, R, m(ts), ps, ts.size(), m(th), ph, never_h);
}
