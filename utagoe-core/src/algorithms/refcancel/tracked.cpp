#include "rc_internal.h"
#include "cancel.h"
#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace utagoe {
namespace rc {

namespace {

void donutTime(std::vector<double>& a, int F, int T, int wide, int gap) {
    parallelFor(F, 16, [&](long long b, long long e) {
        std::vector<double> pre(static_cast<std::size_t>(T) + 1);
        for (long long f = b; f < e; ++f) {
            double* row = a.data() + static_cast<std::size_t>(f) * T;
            pre[0] = 0.0;
            for (int t = 0; t < T; ++t) pre[static_cast<std::size_t>(t) + 1] = pre[static_cast<std::size_t>(t)] + row[t];
            auto sum = [&](int lo, int hi) {
                lo = std::max(lo, 0);
                hi = std::min(hi, T - 1);
                return hi < lo ? 0.0 : pre[static_cast<std::size_t>(hi) + 1] - pre[static_cast<std::size_t>(lo)];
            };
            for (int t = 0; t < T; ++t) row[t] = sum(t - wide, t + wide) - sum(t - gap, t + gap);
        }
    });
}

}

Spec trackedBackground(const Spec& Y, const Spec& B0, const Config& cfg, int sr) {
    const int F = Y.F, T = Y.T, C = Y.C;
    const std::size_t FT = static_cast<std::size_t>(F) * T;
    const int V = C == 2 ? 3 : C;
    const double sideWeight = cfg.trackSideWeight;
    const double midWeight = C == 2 ? cfg.trackMidWeight : 1.0;
    auto view = [&](const Spec& s, int f, int t, int v) -> cd {
        if (v < C) return cd(s.at(f, t, v));
        return (cd(s.at(f, t, 0)) - cd(s.at(f, t, 1))) * 0.5;
    };
    const int wide = std::max(4, static_cast<int>(cfg.trackWideSeconds * sr / cfg.hop));
    const int gap = std::max(2, static_cast<int>(cfg.trackGapSeconds * sr / cfg.hop));
    const double tSmooth = std::max(2.0, 0.25 * sr / cfg.hop);

    double meanPow = 0.0;
    for (int f = 0; f < F; ++f)
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c) meanPow += absSq(cd(B0.at(f, t, c)));
    meanPow /= std::max<double>(1.0, static_cast<double>(FT) * C);
    const double floorv = std::max(meanPow * 1e-5, 1e-14);

    if (C != 2) return B0;
    double sidePow = 0.0, midPow = 0.0;
    const int f0 = static_cast<int>(160.0 * cfg.nFft / sr), f1 = std::min(F, static_cast<int>(8000.0 * cfg.nFft / sr));
    for (int f = f0; f < f1; ++f)
        for (int t = 0; t < T; ++t) {
            const cd r0 = cd(Y.at(f, t, 0)) - cd(B0.at(f, t, 0)), r1 = cd(Y.at(f, t, 1)) - cd(B0.at(f, t, 1));
            sidePow += std::norm((r0 - r1) * 0.5);
            midPow += std::norm((r0 + r1) * 0.5);
        }
    const double widthDb = 10.0 * std::log10(std::max(sidePow, 1e-30) / std::max(midPow, 1e-30));
    const double strength = std::clamp((cfg.trackWidthWideDb - widthDb) / (cfg.trackWidthWideDb - cfg.trackWidthDryDb), 0.0, 1.0);
    if (strength <= 0.0) return B0;

    std::vector<double> fullPow(static_cast<std::size_t>(F), 0.0);
    for (int f = 0; f < F; ++f) {
        double p = 0.0;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < C; ++c) p += absSq(cd(B0.at(f, t, c)));
        fullPow[static_cast<std::size_t>(f)] = p / T * sideWeight * 2.0 * (wide - gap);
    }
    std::vector<cd> h(FT, cd(1, 0));
    std::vector<double> w(FT * V, 1.0);
    std::vector<double> num_re(FT), num_im(FT), den(FT), scale(FT * V);
    for (int it = 0; it < cfg.trackIterations; ++it) {
        if (cancel::requested()) break;
        if (tBlockProgress) tBlockProgress(static_cast<double>(it) / (cfg.trackIterations + 1));
        for (int v = 0; v < V; ++v) {
            std::vector<double> ep(FT);
            for (int f = 0; f < F; ++f)
                for (int t = 0; t < T; ++t) {
                    const std::size_t i = static_cast<std::size_t>(f) * T + t;
                    ep[i] = std::norm(view(Y, f, t, v) - h[i] * view(B0, f, t, v));
                }
            gaussian(ep.data(), F, T, 1, 0, 2.0);
            gaussian(ep.data(), F, T, 1, 1, tSmooth);
            for (int f = 0; f < F; ++f)
                for (int t = 0; t < T; ++t) {
                    const std::size_t i = static_cast<std::size_t>(f) * T + t;
                    const double e = std::abs(view(Y, f, t, v) - h[i] * view(B0, f, t, v));
                    const double s = std::sqrt(ep[i] + floorv);
                    scale[i * V + v] = s;
                    const double r = std::min(1.0, cfg.trackHuber * s / (e + 1e-15));
                    w[i * V + v] = r * r * (v == C ? sideWeight : midWeight);
                }
        }
        for (int f = 0; f < F; ++f)
            for (int t = 0; t < T; ++t) {
                const std::size_t i = static_cast<std::size_t>(f) * T + t;
                cd n(0, 0);
                double d = 0;
                for (int v = 0; v < V; ++v) {
                    const cd b = view(B0, f, t, v), y = view(Y, f, t, v);
                    n += w[i * V + v] * (y - b) * std::conj(b);
                    d += w[i * V + v] * std::norm(b);
                }
                num_re[i] = n.real();
                num_im[i] = n.imag();
                den[i] = d;
            }
        donutTime(num_re, F, T, wide, gap);
        donutTime(num_im, F, T, wide, gap);
        donutTime(den, F, T, wide, gap);
        gaussian(num_re.data(), F, T, 1, 0, cfg.trackFreqSmooth);
        gaussian(num_im.data(), F, T, 1, 0, cfg.trackFreqSmooth);
        gaussian(den.data(), F, T, 1, 0, cfg.trackFreqSmooth);
        for (int f = 0; f < F; ++f) {
            double rm = 0;
            for (int t = 0; t < T; ++t) rm += den[static_cast<std::size_t>(f) * T + t];
            rm /= T;
            const double prior = std::max(cfg.trackPrior * std::max(rm, floorv), cfg.trackFullPrior * fullPow[static_cast<std::size_t>(f)]);
            for (int t = 0; t < T; ++t) {
                const std::size_t i = static_cast<std::size_t>(f) * T + t;
                const cd dh = cd(num_re[i], num_im[i]) / (den[i] + prior + floorv);
                const cd hv = 1.0 + dh;
                h[i] = std::polar(std::clamp(std::abs(hv), 0.7, 1.4), std::clamp(std::arg(hv), -0.5, 0.5));
            }
        }
    }

    std::vector<double> e0(FT, 0.0), e1(FT, 0.0);
    for (int f = 0; f < F; ++f)
        for (int t = 0; t < T; ++t) {
            const std::size_t i = static_cast<std::size_t>(f) * T + t;
            for (int v = 0; v < V; ++v) {
                const cd b = view(B0, f, t, v), y = view(Y, f, t, v);
                const double s2 = scale[i * V + v] * scale[i * V + v];
                auto huber = [&](double x) { return x <= cfg.trackHuber * cfg.trackHuber * s2 ? x : 2 * cfg.trackHuber * std::sqrt(s2 * x) - cfg.trackHuber * cfg.trackHuber * s2; };
                const double wv = v == C ? sideWeight : midWeight;
                e0[i] += wv * huber(std::norm(y - b));
                e1[i] += wv * huber(std::norm(y - h[i] * b));
            }
        }
    const double vs = std::max(2.0, cfg.trackValidateSeconds * sr / cfg.hop);
    gaussian(e0.data(), F, T, 1, 0, cfg.trackValidateBins);
    gaussian(e0.data(), F, T, 1, 1, vs);
    gaussian(e1.data(), F, T, 1, 0, cfg.trackValidateBins);
    gaussian(e1.data(), F, T, 1, 1, vs);
    const double lowStart = 60.0, lowWidth = 100.0;
    Spec out = B0;
    for (int f = 0; f < F; ++f) {
        const double hz = static_cast<double>(f) * sr / cfg.nFft;
        const double lb = std::clamp((hz - lowStart) / lowWidth, 0.0, 1.0);
        for (int t = 0; t < T; ++t) {
            const std::size_t i = static_cast<std::size_t>(f) * T + t;
            const double gain = 1.0 - e1[i] / std::max(e0[i], 1e-30);
            const double rel = std::clamp((gain - cfg.trackAcceptGain) / cfg.trackAcceptRamp, 0.0, 1.0) * lb * strength;
            const cd g = 1.0 + rel * (h[i] - 1.0);
            for (int c = 0; c < C; ++c) out.at(f, t, c) = cf(g * cd(B0.at(f, t, c)));
        }
    }
    return out;
}

}
}
