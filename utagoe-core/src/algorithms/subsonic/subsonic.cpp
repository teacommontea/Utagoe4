#include "subsonic.h"
#include "cancel.h"
#include "mathconst.h"
#include "../refcancel/rc.h"
#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace utagoe {
namespace subsonic {
namespace {

using cd = std::complex<double>;

std::vector<double> firFrom(const std::vector<cd>& G, int N, int lead = -1) {
    if (lead < 0) lead = N / 2;
    std::vector<cd> spec(static_cast<std::size_t>(N));
    for (int q = 0; q <= N / 2; ++q) {
        spec[static_cast<std::size_t>(q)] = G[static_cast<std::size_t>(q)];
        if (q > 0 && q < N / 2) spec[static_cast<std::size_t>(N - q)] = std::conj(G[static_cast<std::size_t>(q)]);
    }
    spec[static_cast<std::size_t>(N / 2)] = cd(spec[static_cast<std::size_t>(N / 2)].real(), 0.0);
    spec[0] = cd(spec[0].real(), 0.0);
    rc::fftDouble(spec, true);
    std::vector<double> h(static_cast<std::size_t>(N));
    for (int j = 0; j < N; ++j) {
        const int src = ((j - lead) % N + N) % N;
        double w;
        if (lead == N / 2) {
            w = 0.42 - 0.5 * std::cos(2.0 * kPi * j / (N - 1)) + 0.08 * std::cos(4.0 * kPi * j / (N - 1));
        } else if (j < lead) {
            w = 0.5 - 0.5 * std::cos(kPi * j / lead);
        } else {
            const double t = static_cast<double>(j - lead) / static_cast<double>(N - lead);
            w = 0.42 + 0.5 * std::cos(kPi * t) + 0.08 * std::cos(2.0 * kPi * t);
        }
        h[static_cast<std::size_t>(j)] = spec[static_cast<std::size_t>(src)].real() * w;
    }
    return h;
}

std::vector<float> filterInterleaved(const std::vector<float>& x, int channels, const std::vector<double>& h, int N, int lead = -1) {
    if (lead < 0) lead = N / 2;
    const std::size_t n = x.size() / static_cast<std::size_t>(channels);
    const std::size_t L = 1 << 17, B = L - static_cast<std::size_t>(N) + 1;
    std::vector<cd> hf(L, 0.0);
    for (int j = 0; j < N; ++j) hf[static_cast<std::size_t>(j)] = h[static_cast<std::size_t>(j)];
    rc::fftDouble(hf, false);
    std::vector<float> y(x.size(), 0.0f);
    const std::size_t blocks = (n + B - 1) / B;
    const std::size_t wave = static_cast<std::size_t>(std::max(1, workerCount()));
    std::vector<std::vector<cd>> bufs(std::min(wave, std::max<std::size_t>(1, blocks)), std::vector<cd>(L));
    for (int pair = 0; pair < channels; pair += 2) {
        const int c0 = pair, c1 = std::min(pair + 1, channels - 1);
        const bool two = c1 != c0;
        std::vector<double> acc0(n + L, 0.0), acc1(two ? n + L : 0, 0.0);
        for (std::size_t first = 0; first < blocks; first += bufs.size()) {
            if (cancel::requested()) return y;
            const std::size_t count = std::min(bufs.size(), blocks - first);
            parallelFor(static_cast<long long>(count), 1, [&](long long b, long long e) {
                for (long long w = b; w < e; ++w) {
                    if (cancel::requested()) return;
                    std::vector<cd>& buf = bufs[static_cast<std::size_t>(w)];
                    const std::size_t s = (first + static_cast<std::size_t>(w)) * B;
                    std::fill(buf.begin(), buf.end(), cd(0, 0));
                    for (std::size_t j = 0; j < B && s + j < n; ++j) {
                        const std::size_t idx = (s + j) * static_cast<std::size_t>(channels);
                        buf[j] = cd(x[idx + static_cast<std::size_t>(c0)], two ? x[idx + static_cast<std::size_t>(c1)] : 0.0f);
                    }
                    rc::fftDouble(buf, false);
                    for (std::size_t j = 0; j < L; ++j) buf[j] *= hf[j];
                    rc::fftDouble(buf, true);
                }
            });
            for (std::size_t w = 0; w < count; ++w) {
                const std::vector<cd>& buf = bufs[w];
                const std::size_t s = (first + w) * B;
                for (std::size_t j = 0; j < L; ++j) {
                    acc0[s + j] += buf[j].real();
                    if (two) acc1[s + j] += buf[j].imag();
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t k = i + static_cast<std::size_t>(lead);
            y[i * static_cast<std::size_t>(channels) + static_cast<std::size_t>(c0)] = static_cast<float>(acc0[k]);
            if (two) y[i * static_cast<std::size_t>(channels) + static_cast<std::size_t>(c1)] = static_cast<float>(acc1[k]);
        }
    }
    return y;
}

}

void subsonicCut(std::vector<float>& x, int channels, int sr) {
    const int N = 1 << 16;
    if (x.size() / static_cast<std::size_t>(channels) < static_cast<std::size_t>(N)) return;
    std::vector<cd> G(static_cast<std::size_t>(N / 2) + 1);
    for (int q = 0; q <= N / 2; ++q) {
        const double f = static_cast<double>(q) * sr / N;
        const double t = std::clamp((f - 12.0) / 10.0, 0.0, 1.0);
        G[static_cast<std::size_t>(q)] = 0.5 - 0.5 * std::cos(kPi * t);
    }
    x = filterInterleaved(x, channels, firFrom(G, N), N);
}

}
}
