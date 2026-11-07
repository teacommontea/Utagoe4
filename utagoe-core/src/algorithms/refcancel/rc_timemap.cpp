#include "rc_internal.h"
#include "fft.h"
#include "cancel.h"
#include "log.h"
#include "mathconst.h"
#include "parallel.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace utagoe {
namespace rc {
namespace {

struct Biquad {
    double b0, b1, b2, a1, a2;
};

Biquad rbj(bool high, double f0, double sr) {
    const double w = 2.0 * kPi * f0 / sr, c = std::cos(w), s = std::sin(w), al = s / (2.0 * 0.7071067811865476);
    const double a0 = 1.0 + al;
    if (high) return {(1.0 + c) / 2.0 / a0, -(1.0 + c) / a0, (1.0 + c) / 2.0 / a0, -2.0 * c / a0, (1.0 - al) / a0};
    return {(1.0 - c) / 2.0 / a0, (1.0 - c) / a0, (1.0 - c) / 2.0 / a0, -2.0 * c / a0, (1.0 - al) / a0};
}

void runBiquad(std::vector<double>& x, const Biquad& q, bool reverse) {
    double z1 = 0.0, z2 = 0.0;
    const long long n = static_cast<long long>(x.size());
    for (long long k = 0; k < n; ++k) {
        double& v = x[static_cast<std::size_t>(reverse ? n - 1 - k : k)];
        const double y = q.b0 * v + z1;
        z1 = q.b1 * v - q.a1 * y + z2;
        z2 = q.b2 * v - q.a2 * y;
        v = y;
    }
}

void bandpass(std::vector<double>& x, double lo, double hi, double sr) {
    const Biquad h = rbj(true, lo, sr), l = rbj(false, std::min(hi, sr * 0.45), sr);
    for (bool rev : {false, true})
        for (int k = 0; k < 2; ++k) {
            runBiquad(x, h, rev);
            runBiquad(x, l, rev);
        }
}

std::vector<double> view(const Audio& a, bool side) {
    std::vector<double> v(a.frames());
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (a.channels < 2) v[i] = side ? 0.0 : a.at(i, 0);
        else v[i] = side ? 0.5 * (a.at(i, 0) - a.at(i, 1)) : 0.5 * (a.at(i, 0) + a.at(i, 1));
    }
    return v;
}

std::vector<double> decimateBy(const std::vector<double>& x, int factor) {
    std::vector<double> y(x.size() / static_cast<std::size_t>(factor));
    for (std::size_t i = 0; i < y.size(); ++i) {
        double s = 0.0;
        for (int k = 0; k < factor; ++k) s += x[i * static_cast<std::size_t>(factor) + static_cast<std::size_t>(k)];
        y[i] = s / factor;
    }
    return y;
}

double kaiser(double r, double beta) {
    if (std::fabs(r) >= 1.0) return 0.0;
    return besselI0(beta * std::sqrt(1.0 - r * r)) / besselI0(beta);
}

std::vector<double> warpSignal(const std::vector<double>& x, const std::vector<double>& centers, const std::vector<double>& delays, int taps, std::size_t outLen) {
    const long long n = static_cast<long long>(x.size());
    std::vector<double> out(outLen, 0.0);
    const int half = taps / 2;
    const int table = 2048;
    std::vector<double> win(static_cast<std::size_t>(table) + 2);
    for (int i = 0; i <= table + 1; ++i) win[static_cast<std::size_t>(i)] = kaiser(std::min(1.0, static_cast<double>(i) / table), 8.0);
    parallelFor(static_cast<long long>(outLen), 8192, [&](long long b, long long e) {
        std::size_t seg = 0;
        for (long long i = b; i < e; ++i) {
            const double t = static_cast<double>(i);
            while (seg + 1 < centers.size() && centers[seg + 1] < t) ++seg;
            double d;
            if (t <= centers.front()) d = delays.front();
            else if (t >= centers.back()) d = delays.back();
            else {
                const double f = (t - centers[seg]) / (centers[seg + 1] - centers[seg]);
                d = delays[seg] + f * (delays[seg + 1] - delays[seg]);
            }
            const double p = t - d;
            const long long base = static_cast<long long>(std::floor(p));
            const double frac = p - static_cast<double>(base);
            const double s0 = std::sin(kPi * frac);
            double acc = 0.0, wsum = 0.0;
            for (int k = -half + 1; k <= half; ++k) {
                const double dist = frac - k;
                const double r = std::fabs(dist) / half;
                const double kw = r >= 1.0 ? 0.0 : win[static_cast<std::size_t>(r * table)];
                const double s = dist == 0.0 ? 1.0 : ((k & 1) ? -s0 : s0) / (kPi * dist);
                const double w = s * kw;
                wsum += w;
                const long long idx = base + k;
                if (idx >= 0 && idx < n) acc += x[static_cast<std::size_t>(idx)] * w;
            }
            out[static_cast<std::size_t>(i)] = wsum != 0.0 ? acc / wsum : 0.0;
        }
    });
    return out;
}

void cpuFftMany(const std::vector<std::vector<cd>*>& arrays, bool inverse) {
    parallelFor(static_cast<long long>(arrays.size()), 1, [&](long long b, long long e) {
        for (long long i = b; i < e; ++i) fftDouble(*arrays[static_cast<std::size_t>(i)], inverse);
    });
}

struct CorrJob {
    const double* a;
    const double* b;
    double ea = 0.0, eb = 0.0;
    std::vector<cd> A, B;
};

void corrBatch(std::vector<CorrJob>& jobs, int len, int maxLag, std::vector<std::vector<double>>& out) {
    std::size_t m = 1;
    while (m < static_cast<std::size_t>(len + maxLag + 1)) m <<= 1;
    const long long J = static_cast<long long>(jobs.size());
    parallelFor(J, 1, [&](long long j0, long long j1) {
        for (long long j = j0; j < j1; ++j) {
            CorrJob& q = jobs[static_cast<std::size_t>(j)];
            q.ea = 0.0;
            q.eb = 0.0;
            for (int i = 0; i < len; ++i) {
                q.ea += q.a[i] * q.a[i];
                q.eb += q.b[i] * q.b[i];
            }
            q.A.assign(m, cd(0, 0));
            q.B.assign(m, cd(0, 0));
            if (q.ea < 1e-20 || q.eb < 1e-20) continue;
            for (int i = 0; i < len; ++i) {
                q.A[static_cast<std::size_t>(i)] = q.a[i];
                q.B[static_cast<std::size_t>(i)] = q.b[i];
            }
        }
    });
    std::vector<std::vector<cd>*> fwd;
    for (CorrJob& q : jobs)
        if (q.ea >= 1e-20 && q.eb >= 1e-20) {
            fwd.push_back(&q.A);
            fwd.push_back(&q.B);
        }
    cpuFftMany(fwd, false);
    std::vector<std::vector<cd>*> inv;
    for (CorrJob& q : jobs)
        if (q.ea >= 1e-20 && q.eb >= 1e-20) {
            for (std::size_t k = 0; k < m; ++k) q.A[k] = k == 0 || k > m / 2 ? cd(0, 0) : 2.0 * q.A[k] * std::conj(q.B[k]);
            inv.push_back(&q.A);
        }
    cpuFftMany(inv, true);
    out.assign(jobs.size(), std::vector<double>(static_cast<std::size_t>(2 * maxLag + 1), 0.0));
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        CorrJob& q = jobs[j];
        if (q.ea < 1e-20 || q.eb < 1e-20) continue;
        const double nrm = std::sqrt(q.ea * q.eb);
        for (int l = -maxLag; l <= maxLag; ++l) {
            const std::size_t at = static_cast<std::size_t>((l % static_cast<long long>(m) + static_cast<long long>(m)) % static_cast<long long>(m));
            out[j][static_cast<std::size_t>(l + maxLag)] = std::abs(q.A[at]) / nrm;
        }
        std::vector<cd>().swap(q.A);
        std::vector<cd>().swap(q.B);
    }
}

void peakOf(const std::vector<double>& c, int maxLag, double& lag, double& score) {
    int k = 0;
    for (int i = 1; i < static_cast<int>(c.size()); ++i)
        if (std::fabs(c[static_cast<std::size_t>(i)]) > std::fabs(c[static_cast<std::size_t>(k)])) k = i;
    double frac = 0.0;
    if (k > 0 && k + 1 < static_cast<int>(c.size())) {
        const double a = std::fabs(c[static_cast<std::size_t>(k - 1)]), b = std::fabs(c[static_cast<std::size_t>(k)]), d = std::fabs(c[static_cast<std::size_t>(k + 1)]);
        const double den = a - 2.0 * b + d;
        if (std::fabs(den) > 1e-30) frac = std::clamp(0.5 * (a - d) / den, -0.5, 0.5);
    }
    lag = k - maxLag + frac;
    score = std::fabs(c[static_cast<std::size_t>(k)]);
}

void smoothResiduals(std::vector<double>& r, const std::vector<char>& good, int med, int box) {
    const int n = static_cast<int>(r.size());
    std::vector<int> idx;
    for (int i = 0; i < n; ++i)
        if (good[static_cast<std::size_t>(i)]) idx.push_back(i);
    std::vector<double> filled(r.size());
    for (int i = 0; i < n; ++i) {
        auto it = std::lower_bound(idx.begin(), idx.end(), i);
        if (it == idx.begin()) filled[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(idx.front())];
        else if (it == idx.end()) filled[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(idx.back())];
        else {
            const int hi = *it, lo = *(it - 1);
            const double f = hi == lo ? 0.0 : static_cast<double>(i - lo) / (hi - lo);
            filled[static_cast<std::size_t>(i)] = r[static_cast<std::size_t>(lo)] + f * (r[static_cast<std::size_t>(hi)] - r[static_cast<std::size_t>(lo)]);
        }
    }
    std::vector<double> m(r.size());
    std::vector<double> w;
    for (int i = 0; i < n; ++i) {
        w.clear();
        for (int k = -med / 2; k <= med / 2; ++k) w.push_back(filled[static_cast<std::size_t>(std::clamp(i + k, 0, n - 1))]);
        std::nth_element(w.begin(), w.begin() + static_cast<long long>(w.size() / 2), w.end());
        m[static_cast<std::size_t>(i)] = w[w.size() / 2];
    }
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int k = -box; k <= box; ++k) s += m[static_cast<std::size_t>(std::clamp(i + k, 0, n - 1))];
        r[static_cast<std::size_t>(i)] = s / (2 * box + 1);
    }
}

constexpr double kMinMapSpread = 3.0;
constexpr double kCandidateMargin = 0.99;
constexpr std::size_t kBatchBytes = 160u << 20;
constexpr int kMaxFramePasses = 16;
constexpr double kFramePassStop = 0.005;
constexpr int kMinFramePasses = 8;

struct Stage {
    int factor;
    double lo, hi;
    int passes;
    int taps;
    double wideLag, narrowLag;
    int widePasses;
    double minScore;
    int med, box;
    double win;
};

bool runStage(const Audio& mix, const Audio& ref, int sr, const Stage& st, const std::vector<double>& centers, std::vector<double>& delays,
              double from, double to) {
    const bool stereo = mix.channels >= 2 && ref.channels >= 2;
    std::vector<double> sig[4];
    for (int v = 0; v < (stereo ? 2 : 1); ++v) {
        std::vector<double> a = view(mix, v == 1), b = view(ref, v == 1);
        bandpass(a, st.lo, st.hi, sr);
        bandpass(b, st.lo, st.hi, sr);
        sig[v * 2] = st.factor > 1 ? decimateBy(a, st.factor) : std::move(a);
        sig[v * 2 + 1] = st.factor > 1 ? decimateBy(b, st.factor) : std::move(b);
    }
    const double rate = static_cast<double>(sr) / st.factor;
    const int W = static_cast<int>(st.win * rate);
    for (int it = 0; it < st.passes; ++it) {
        if (cancel::requested()) return false;
        log::Bar::report(from + (to - from) * it / st.passes, "time map");
        std::vector<double> c2(centers.size()), d2(delays.size());
        for (std::size_t i = 0; i < centers.size(); ++i) {
            c2[i] = centers[i] / st.factor;
            d2[i] = delays[i] / st.factor;
        }
        std::vector<double> warped[2];
        for (int v = 0; v < (stereo ? 2 : 1); ++v) warped[v] = warpSignal(sig[v * 2 + 1], c2, d2, st.taps, sig[v * 2].size());
        const int L = std::max(4, static_cast<int>((it < st.widePasses ? st.wideLag : st.narrowLag) * rate) + (st.factor > 1 ? 4 : 0));
        std::vector<double> r(centers.size(), 0.0);
        std::vector<char> good(centers.size(), 0);
        const int views = stereo ? 2 : 1;
        std::size_t m = 1;
        while (m < static_cast<std::size_t>(W + L + 1)) m <<= 1;
        const std::size_t perBatch = std::max<std::size_t>(1, kBatchBytes / (m * sizeof(cd) * 2 * static_cast<std::size_t>(views)));
        for (std::size_t first = 0; first < centers.size(); first += perBatch) {
            if (cancel::requested()) return false;
            const std::size_t last = std::min(centers.size(), first + perBatch);
            std::vector<CorrJob> jobs;
            std::vector<std::size_t> owner;
            for (std::size_t i = first; i < last; ++i) {
                const long long start = static_cast<long long>(c2[i]) - W / 2;
                if (start < 0 || start + W > static_cast<long long>(sig[0].size())) continue;
                for (int v = 0; v < views; ++v) {
                    CorrJob q;
                    q.a = sig[v * 2].data() + start;
                    q.b = warped[v].data() + start;
                    jobs.push_back(std::move(q));
                    owner.push_back(i);
                }
            }
            std::vector<std::vector<double>> cs;
            corrBatch(jobs, W, L, cs);
            for (std::size_t j = 0; j < jobs.size(); j += static_cast<std::size_t>(views)) {
                const std::size_t i = owner[j];
                std::vector<double> acc(static_cast<std::size_t>(2 * L + 1), 0.0);
                double weight = 0.0;
                for (int v = 0; v < views; ++v) {
                    const std::vector<double>& c = cs[j + static_cast<std::size_t>(v)];
                    double q = 0.0;
                    for (double x : c) q = std::max(q, std::fabs(x));
                    for (std::size_t k = 0; k < acc.size(); ++k) acc[k] += c[k] * q;
                    weight += 1.0;
                }
                double lag, score;
                peakOf(acc, L, lag, score);
                score /= std::sqrt(weight);
                if (score > st.minScore && std::fabs(lag) < L - 1) {
                    r[i] = lag * st.factor;
                    good[i] = 1;
                }
            }
        }
        if (cancel::requested()) return false;
        int count = 0;
        for (char g : good) count += g;
        if (count < 4) break;
        smoothResiduals(r, good, st.med, st.box);
        for (std::size_t i = 0; i < delays.size(); ++i) delays[i] += r[i];
    }
    return true;
}

constexpr int kFrameN = 8192;
constexpr int kFrameHop = 1024;
constexpr double kBandLo = 100.0;
constexpr double kBandHi = 6000.0;

struct FrameData {
    int T = 0, C = 0, b0 = 0, b1 = 0, sr = 0;
    std::vector<cf> P;
    std::vector<float> PA, PB;
    std::vector<double> om, centre;
    int nb() const { return b1 - b0; }
    std::size_t at(int k, int c, int b) const {
        return (static_cast<std::size_t>(k) * C + static_cast<std::size_t>(c)) * static_cast<std::size_t>(nb()) + static_cast<std::size_t>(b - b0);
    }
};

bool buildFrames(const Audio& mix, const Audio& warped, int sr, FrameData& fd) {
    const long long n = static_cast<long long>(mix.frames());
    fd.sr = sr;
    fd.C = std::min(mix.channels, warped.channels);
    fd.T = n > kFrameN ? static_cast<int>((n - kFrameN) / kFrameHop + 1) : 0;
    fd.b0 = static_cast<int>(std::ceil(kBandLo * kFrameN / sr));
    fd.b1 = std::min(kFrameN / 2, static_cast<int>(kBandHi * kFrameN / sr) + 1);
    if (fd.T < 8 || fd.b1 <= fd.b0) return false;
    const std::size_t cells = static_cast<std::size_t>(fd.T) * fd.C * static_cast<std::size_t>(fd.nb());
    fd.P.assign(cells, cf(0, 0));
    fd.PA.assign(cells, 0.0f);
    fd.PB.assign(cells, 0.0f);
    fd.om.resize(static_cast<std::size_t>(fd.nb()));
    for (int b = fd.b0; b < fd.b1; ++b) fd.om[static_cast<std::size_t>(b - fd.b0)] = 2.0 * kPi * b / kFrameN;
    fd.centre.resize(static_cast<std::size_t>(fd.T));
    for (int k = 0; k < fd.T; ++k) fd.centre[static_cast<std::size_t>(k)] = static_cast<double>(k) * kFrameHop + kFrameN / 2.0;
    std::vector<float> window(static_cast<std::size_t>(kFrameN));
    for (int i = 0; i < kFrameN; ++i) window[static_cast<std::size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / kFrameN));
    const FftTables tables(static_cast<std::size_t>(kFrameN));
    const long long wn = static_cast<long long>(warped.frames());
    parallelFor(static_cast<long long>(fd.T) * fd.C, 16, [&](long long j0, long long j1) {
        std::vector<float> buf(static_cast<std::size_t>(kFrameN) * 2);
        for (long long j = j0; j < j1; ++j) {
            if (cancel::requested()) return;
            const int k = static_cast<int>(j / fd.C), c = static_cast<int>(j % fd.C);
            const long long start = static_cast<long long>(k) * kFrameHop;
            for (int i = 0; i < kFrameN; ++i) {
                const long long t = start + i;
                const float w = window[static_cast<std::size_t>(i)];
                buf[static_cast<std::size_t>(2 * i)] = t < n ? mix.at(static_cast<std::size_t>(t), c) * w : 0.0f;
                buf[static_cast<std::size_t>(2 * i + 1)] = t < wn ? warped.at(static_cast<std::size_t>(t), c) * w : 0.0f;
            }
            fft_forward(buf.data(), static_cast<std::size_t>(kFrameN), tables);
            for (int b = fd.b0; b < fd.b1; ++b) {
                const cf z(buf[static_cast<std::size_t>(2 * b)], buf[static_cast<std::size_t>(2 * b + 1)]);
                const int r = (kFrameN - b) % kFrameN;
                const cf zr(buf[static_cast<std::size_t>(2 * r)], -buf[static_cast<std::size_t>(2 * r + 1)]);
                const cf a = 0.5f * (z + zr);
                const cf bb = cf(0.0f, -0.5f) * (z - zr);
                const std::size_t q = fd.at(k, c, b);
                fd.P[q] = a * std::conj(bb);
                fd.PA[q] = std::norm(a);
                fd.PB[q] = std::norm(bb);
            }
        }
    });
    return !cancel::requested();
}

std::vector<cd> frameTransfer(const FrameData& fd, const std::vector<double>& shift, int c, bool unit, double& tauOut) {
    const int nb = fd.nb();
    const int chunks = std::max(1, workerCount());
    std::vector<std::vector<cd>> num(static_cast<std::size_t>(chunks), std::vector<cd>(static_cast<std::size_t>(nb), cd(0, 0)));
    std::vector<std::vector<double>> den(static_cast<std::size_t>(chunks), std::vector<double>(static_cast<std::size_t>(nb), 0.0));
    parallelFor(chunks, 1, [&](long long c0, long long c1) {
        for (long long ch = c0; ch < c1; ++ch)
            for (int k = static_cast<int>(ch); k < fd.T; k += chunks) {
                const double s = shift[static_cast<std::size_t>(k)];
                for (int b = 0; b < nb; ++b) {
                    const std::size_t q = fd.at(k, c, fd.b0 + b);
                    num[static_cast<std::size_t>(ch)][static_cast<std::size_t>(b)] += cd(fd.P[q]) * std::polar(1.0, fd.om[static_cast<std::size_t>(b)] * s);
                    den[static_cast<std::size_t>(ch)][static_cast<std::size_t>(b)] += fd.PB[q];
                }
            }
    });
    std::vector<cd> n(static_cast<std::size_t>(nb), cd(0, 0));
    std::vector<double> d(static_cast<std::size_t>(nb), 0.0);
    for (int ch = 0; ch < chunks; ++ch)
        for (int b = 0; b < nb; ++b) {
            n[static_cast<std::size_t>(b)] += num[static_cast<std::size_t>(ch)][static_cast<std::size_t>(b)];
            d[static_cast<std::size_t>(b)] += den[static_cast<std::size_t>(ch)][static_cast<std::size_t>(b)];
        }
    std::vector<cd> h(static_cast<std::size_t>(nb));
    for (int b = 0; b < nb; ++b) {
        cd sn(0, 0);
        double sd = 0.0;
        for (int k = -4; k <= 4; ++k) {
            const int j = std::clamp(b + k, 0, nb - 1);
            sn += n[static_cast<std::size_t>(j)];
            sd += d[static_cast<std::size_t>(j)];
        }
        h[static_cast<std::size_t>(b)] = sn / (sd + 1e-20);
    }
    tauOut = 0.0;
    if (!unit) return h;
    double tn = 0.0, td = 0.0;
    for (int b = 0; b < nb; ++b) {
        const double w = std::norm(h[static_cast<std::size_t>(b)]) + 1e-30, om = fd.om[static_cast<std::size_t>(b)];
        tn += w * om * std::arg(h[static_cast<std::size_t>(b)]);
        td += w * om * om;
    }
    const double tau = -tn / (td + 1e-30);
    for (int b = 0; b < nb; ++b) h[static_cast<std::size_t>(b)] = std::polar(1.0, std::arg(h[static_cast<std::size_t>(b)]) + fd.om[static_cast<std::size_t>(b)] * tau);
    tauOut = tau;
    return h;
}

double framePass(const FrameData& fd, std::vector<double>& shift, double fHi) {
    const int T = fd.T, nb = fd.nb(), C = fd.C;
    std::vector<std::vector<cd>> hp(static_cast<std::size_t>(C));
    for (int c = 0; c < C; ++c) {
        double tau;
        hp[static_cast<std::size_t>(c)] = frameTransfer(fd, shift, c, true, tau);
    }
    const int bHi = std::min(nb, static_cast<int>(fHi * kFrameN / fd.sr) + 1 - fd.b0);
    std::vector<double> num(static_cast<std::size_t>(T), 0.0), den(static_cast<std::size_t>(T), 1e-30);
    parallelFor(T, 32, [&](long long k0, long long k1) {
        for (long long k = k0; k < k1; ++k) {
            const double s = shift[static_cast<std::size_t>(k)];
            double nu = 0.0, de = 0.0;
            for (int b = 0; b < bHi; ++b) {
                const double om = fd.om[static_cast<std::size_t>(b)];
                const cd rot = std::polar(1.0, om * s);
                cd x(0, 0);
                double pa = 0.0, pb = 0.0;
                for (int c = 0; c < C; ++c) {
                    const std::size_t q = fd.at(static_cast<int>(k), c, fd.b0 + b);
                    x += std::conj(hp[static_cast<std::size_t>(c)][static_cast<std::size_t>(b)]) * cd(fd.P[q]) * rot;
                    pa += fd.PA[q];
                    pb += fd.PB[q];
                }
                const double w = pb * pb / (pa + pb + 1e-30);
                nu += w * om * std::arg(x);
                de += w * om * om;
            }
            num[static_cast<std::size_t>(k)] = nu;
            den[static_cast<std::size_t>(k)] = de + 1e-30;
        }
    });
    std::vector<double> sorted = den;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<long long>(sorted.size() / 2), sorted.end());
    const double md = sorted[sorted.size() / 2] + 1e-30;
    std::vector<double> cdv(static_cast<std::size_t>(T)), conf(static_cast<std::size_t>(T)), moved(static_cast<std::size_t>(T));
    for (int k = 0; k < T; ++k) {
        conf[static_cast<std::size_t>(k)] = den[static_cast<std::size_t>(k)] / md;
        cdv[static_cast<std::size_t>(k)] = conf[static_cast<std::size_t>(k)] * num[static_cast<std::size_t>(k)] / den[static_cast<std::size_t>(k)];
    }
    gaussian(cdv.data(), T, 1, 1, 0, 3.0);
    gaussian(conf.data(), T, 1, 1, 0, 3.0);
    for (int k = 0; k < T; ++k) {
        const double step = cdv[static_cast<std::size_t>(k)] / (conf[static_cast<std::size_t>(k)] + 0.05);
        shift[static_cast<std::size_t>(k)] -= step;
        moved[static_cast<std::size_t>(k)] = std::fabs(step);
    }
    std::nth_element(moved.begin(), moved.begin() + static_cast<long long>(moved.size() / 2), moved.end());
    return moved[moved.size() / 2];
}

double frameResidual(const FrameData& fd, const std::vector<double>& shift) {
    double err = 0.0, sig = 0.0;
    const int nb = fd.nb();
    for (int c = 0; c < fd.C; ++c) {
        double tau;
        const std::vector<cd> h = frameTransfer(fd, shift, c, false, tau);
        const int chunks = std::max(1, workerCount());
        std::vector<double> e(static_cast<std::size_t>(chunks), 0.0), s(static_cast<std::size_t>(chunks), 0.0);
        parallelFor(chunks, 1, [&](long long c0, long long c1) {
            for (long long ch = c0; ch < c1; ++ch)
                for (int k = static_cast<int>(ch); k < fd.T; k += chunks) {
                    const double sh = shift[static_cast<std::size_t>(k)];
                    for (int b = 0; b < nb; ++b) {
                        const std::size_t q = fd.at(k, c, fd.b0 + b);
                        const cd hv = h[static_cast<std::size_t>(b)];
                        const double ib = std::norm(hv) * fd.PB[q];
                        if (ib * 2.25 <= fd.PA[q]) continue;
                        const cd p = cd(fd.P[q]) * std::polar(1.0, fd.om[static_cast<std::size_t>(b)] * sh);
                        e[static_cast<std::size_t>(ch)] += fd.PA[q] - 2.0 * (std::conj(hv) * p).real() + ib;
                        s[static_cast<std::size_t>(ch)] += ib;
                    }
                }
        });
        for (int ch = 0; ch < chunks; ++ch) {
            err += e[static_cast<std::size_t>(ch)];
            sig += s[static_cast<std::size_t>(ch)];
        }
    }
    return err / (sig + 1e-30);
}

}

void refineTimeMap(const Audio& mix, const Audio& ref, int sr, Alignment& al) {
    const double total = static_cast<double>(mix.frames());
    if (total < sr * 8.0) return;
    std::vector<double> centers;
    for (double x = 0.5 * sr; x < total - 0.5 * sr; x += 0.5 * sr) centers.push_back(x);
    if (centers.size() < 8) return;
    std::vector<double> delays(centers.size());
    for (std::size_t i = 0; i < centers.size(); ++i) delays[i] = al.delay(centers[i]);
    const Stage coarse{4, 150.0, 3000.0, 6, 16, 0.06, 0.015, 3, 0.2, 9, 3, 1.0};
    const Stage full{1, 150.0, 8000.0, 2, 24, 24.0 / sr, 8.0 / sr, 1, 0.3, 7, 2, 1.0};
    if (!runStage(mix, ref, sr, coarse, centers, delays, 0.22, 0.5)) return;
    if (!runStage(mix, ref, sr, full, centers, delays, 0.5, 0.85)) return;
    std::vector<double> dev(delays.size());
    for (std::size_t i = 0; i < delays.size(); ++i) dev[i] = delays[i] - al.delay(centers[i]);
    std::vector<double> sorted = dev;
    std::nth_element(sorted.begin(), sorted.begin() + static_cast<long long>(sorted.size() / 2), sorted.end());
    const double bias = sorted[sorted.size() / 2];
    double spread = 0.0;
    for (std::size_t i = 0; i < delays.size(); ++i) {
        delays[i] -= bias;
        spread = std::max(spread, std::fabs(dev[i] - bias));
    }
    if (spread < kMinMapSpread)
        for (std::size_t i = 0; i < delays.size(); ++i) delays[i] = al.delay(centers[i]);

    log::Bar::report(0.85, "time map: frame spectra");
    Alignment coarseAl = al;
    coarseAl.mapT = centers;
    coarseAl.mapD = delays;
    std::vector<char> valid;
    FrameData fd;
    {
        const Audio warped = warpReference(ref, mix.frames(), coarseAl, 48, valid);
        if (cancel::requested()) return;
        if (!buildFrames(mix, warped, sr, fd)) return;
    }
    std::vector<double> shift(static_cast<std::size_t>(fd.T), 0.0);
    const std::vector<double> none = shift;
    int passes = 0;
    for (; passes < kMaxFramePasses; ++passes) {
        if (cancel::requested()) return;
        log::Bar::report(0.91 + 0.05 * passes / kMaxFramePasses, "time map: frame by frame, pass " + std::to_string(passes + 1));
        const double moved = framePass(fd, shift, passes == 0 ? 2000.0 : 6000.0);
        if (passes + 1 >= kMinFramePasses && moved < kFramePassStop) {
            ++passes;
            break;
        }
    }
    log::Bar::report(0.96, "time map: comparing the candidates");
    const double r0 = frameResidual(fd, none), r1 = frameResidual(fd, shift);
    const bool refined = r1 < kCandidateMargin * r0;
    log::detail("  time map: leftover where the instrumental dominates %.4f / %.4f (%d frame passes); using %s", r0, r1, passes,
                refined ? "frame by frame" : "anchors every 0.5 s");
    if (refined) {
        std::vector<double> t(static_cast<std::size_t>(fd.T)), d(static_cast<std::size_t>(fd.T));
        for (int k = 0; k < fd.T; ++k) {
            t[static_cast<std::size_t>(k)] = fd.centre[static_cast<std::size_t>(k)];
            d[static_cast<std::size_t>(k)] = coarseAl.delay(t[static_cast<std::size_t>(k)]) + shift[static_cast<std::size_t>(k)];
        }
        centers.swap(t);
        delays.swap(d);
    } else if (spread < kMinMapSpread) {
        log::detail("  time map: the delay stays within %.1f samples of the straight-line fit; keeping the straight line", spread);
        log::Bar::report(1.0, "time map done");
        return;
    }
    spread = 0.0;
    for (std::size_t i = 0; i < delays.size(); ++i) spread = std::max(spread, std::fabs(delays[i] - al.delay(centers[i])));
    al.mapT = std::move(centers);
    al.mapD = std::move(delays);
    al.mapSpread = spread;
    log::detail("  time map: delay moves up to %.1f samples away from the straight-line fit", spread);
    log::Bar::report(1.0, "time map done");
}

}
}
