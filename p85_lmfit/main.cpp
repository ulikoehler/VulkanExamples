// SPDX-License-Identifier: CC0-1.0
//
// p85_lmfit — batched Levenberg–Marquardt curve fitting in one Vulkan
// compute dispatch.
//
// This is a self-contained, from-scratch implementation (no code from
// VolcanoPlot or elsewhere): a generic LM solver for small parametric
// models, run once per curve. The GPU kernel assigns ONE WORKGROUP
// (64 threads) per curve and executes the entire LM loop on device —
// numeric-Jacobian normal equations, a serial 5x5 Cholesky solve on
// thread 0, Marquardt damping with Jacobian reuse on rejected steps,
// and shared-memory tree reductions for the per-point partial sums.
//
// Models (per-curve model id, 5 parameter slots, unused slots = 0):
//   0  damped oscillation   y = A·exp(-t/τ)·cos(ωt+φ) + c      (5 par)
//   1  double exponential   y = A1·exp(-t/τ1) + A2·exp(-t/τ2) + c (5 par)
//   2  stretched exponential y = A·exp(-(t/τ)^β) + c            (4 par)
//
// fp64 note: Vulkan GLSL has `double` arithmetic but no double
// exp/cos/log, so the kernel carries its own soft-float
// transcendentals (argument reduction + Taylor series, ~1e-16 rel).
//
//   ./app                    verify: GPU vs CPU fits on noisy curves
//   ./app --bench [nc] [m] [iters]
//                            time GPU dispatch vs CPU (1 thread and
//                            all cores) — default 8192 curves x 224 pts
//   ./app --dump DIR         write fit CSVs for plotting
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc

#include "vkmini.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// ─────────────────────────────────────────────────────────────────
// Models — CPU side. The GLSL kernel below mirrors these exactly
// (same parameter order, same clamps, same finite-difference step).
// ─────────────────────────────────────────────────────────────────

constexpr int kMaxParams = 5;

int pcountFor(int model) { return model == 2 ? 4 : 5; }

// params p[0..4]; only the first pcountFor(model) entries are used.
double modelEval(int model, double t, const double* p) {
    if (model == 0) { // damped oscillation: A·exp(-t/τ)·cos(ωt+φ)+c
        double tau = p[1] > 1e-9 ? p[1] : 1e-9;
        return p[0] * std::exp(-t / tau) * std::cos(p[2] * t + p[3]) +
               p[4];
    }
    if (model == 1) { // double exponential
        double t1 = p[1] > 1e-9 ? p[1] : 1e-9;
        double t2 = p[3] > 1e-9 ? p[3] : 1e-9;
        return p[0] * std::exp(-t / t1) + p[2] * std::exp(-t / t2) +
               p[4];
    }
    // stretched exponential (Kohlrausch): A·exp(-(t/τ)^β)+c, p[3]=c
    double tau = p[1] > 1e-9 ? p[1] : 1e-9;
    double beta = p[2] > 0.05 ? p[2] : 0.05;
    double u = t / tau;
    double pw = std::exp(beta * std::log(u > 1e-300 ? u : 1e-300));
    return p[0] * std::exp(-pw) + p[3];
}

// ─────────────────────────────────────────────────────────────────
// CPU Levenberg–Marquardt — scalar reference, one curve at a time.
// Mirrors the GPU kernel's algorithm step for step.
// ─────────────────────────────────────────────────────────────────

// Solve (A + λ·diag(A))·δ = -g for the leading p×p block of A
// (row-major, full storage). Returns false when Cholesky fails.
bool cholSolve(const double* A, const double* g, int p, double lambda,
               double* delta) {
    double L[5][5] = {}, d[5] = {}, y[5] = {};
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * 5 + j];
            if (i == j) {
                double dg = A[i * 5 + i] > 1e-30 ? A[i * 5 + i] : 1.0;
                s += lambda * dg;
            }
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > 1e-300) || !std::isfinite(s)) return false;
                L[i][i] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    for (int i = 0; i < p; ++i) {
        double s = -g[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = p - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < p; ++k) s -= L[k][i] * d[k];
        d[i] = s / L[i][i];
    }
    for (int i = 0; i < p; ++i) delta[i] = d[i];
    return true;
}

struct FitResult {
    double params[kMaxParams] = {};
    double cost = std::numeric_limits<double>::infinity();
    uint32_t iters = 0;
};

FitResult lmFitCpu(int model, const double* t, const double* y, uint32_t m,
                   const double* p0, uint32_t maxIter) {
    const int P = pcountFor(model);
    FitResult res;
    double p[kMaxParams] = {}, pt[kMaxParams] = {};
    std::memcpy(p, p0, sizeof(p));
    std::memcpy(pt, p0, sizeof(pt));
    double lambda = 1e-3, cost = std::numeric_limits<double>::infinity();
    int rej = 0;

    for (uint32_t it = 0; it < maxIter; ++it) {
        res.iters = it + 1;
        // Jacobian pass: normal equations A=JᵀJ, g=Jᵀr, cost=Σr²
        double A[25] = {}, g[5] = {}, lc = 0;
        for (uint32_t i = 0; i < m; ++i) {
            double f0 = modelEval(model, t[i], p);
            double r = f0 - y[i];
            lc += r * r;
            double J[5];
            for (int j = 0; j < P; ++j) {
                double h = 1e-6 * std::max(1.0, std::fabs(p[j]));
                double pj = p[j];
                p[j] = pj + h;
                double fp = modelEval(model, t[i], p);
                p[j] = pj;
                J[j] = (fp - f0) / h;
            }
            for (int j = 0; j < P; ++j) {
                g[j] += J[j] * r;
                for (int k = 0; k < P; ++k) A[j * 5 + k] += J[j] * J[k];
            }
        }
        cost = lc;

        // LM inner loop: retry with larger λ reusing JᵀJ/Jᵀr
        bool accepted = false, giveUp = false;
        for (int tr = 0; tr < 12 && !giveUp; ++tr) {
            double delta[5] = {};
            if (!cholSolve(A, g, P, lambda, delta)) {
                lambda *= 10;
                if (++rej >= 10 || lambda > 1e12) giveUp = true;
                continue;
            }
            for (int j = 0; j < P; ++j) pt[j] = p[j] + delta[j];
            for (int j = P; j < kMaxParams; ++j) pt[j] = p[j];
            double ct = 0;
            for (uint32_t i = 0; i < m; ++i) {
                double r = modelEval(model, t[i], pt) - y[i];
                ct += r * r;
            }
            if (ct < cost && std::isfinite(ct)) {
                double prev = cost;
                std::memcpy(p, pt, sizeof(p));
                cost = ct;
                lambda = std::max(lambda * 0.1, 1e-13);
                rej = 0;
                accepted = true;
                if (std::fabs(prev - ct) <=
                    1e-12 * std::max(1.0, ct))
                    giveUp = true;
                break;  // step accepted → recompute J at new point
            }
            lambda *= 10;
            if (++rej >= 10 || lambda > 1e12) giveUp = true;
        }
        if (!accepted || giveUp) break;
    }
    std::memcpy(res.params, p, sizeof(p));
    res.cost = cost;
    return res;
}

// ─────────────────────────────────────────────────────────────────
// Problem generation — deterministic RNG, noisy + outlier-corrupted
// curves with deliberately imperfect initial guesses.
// ─────────────────────────────────────────────────────────────────

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    double uni() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double sym() { return uni() * 2.0 - 1.0; }
};

struct Problem {
    uint32_t nc = 0, m = 0, maxIter = 0;
    std::vector<double> t, y, p0;
    std::vector<uint32_t> model;
};

void trueParams(int model, Rng& rng, double* p) {
    for (int j = 0; j < kMaxParams; ++j) p[j] = 0;
    auto pos = [&](double lo, double hi) {
        return lo + rng.uni() * (hi - lo);
    };
    if (model == 0) {
        p[0] = pos(0.6, 1.8);   // A
        p[1] = pos(1.5, 4.0);   // τ
        p[2] = pos(3.0, 9.0);   // ω
        p[3] = rng.sym() * 3.14159265358979; // φ
        p[4] = rng.sym() * 0.15;             // c
    } else if (model == 1) {
        p[0] = pos(0.6, 1.6);   // A1
        p[1] = pos(0.3, 1.4);   // τ1
        p[2] = pos(0.4, 1.2);   // A2
        p[3] = pos(2.0, 6.0);   // τ2
        p[4] = rng.sym() * 0.15;
    } else {
        p[0] = pos(0.6, 1.8);
        p[1] = pos(1.0, 4.0);
        p[2] = pos(0.4, 1.3);   // β
        p[3] = rng.sym() * 0.15; // c (slot 3 for this model)
    }
}

Problem genProblem(uint64_t seed, uint32_t nc, uint32_t m,
                   uint32_t maxIter, double noiseRel, double spread,
                   double outlierFrac) {
    Problem pr;
    pr.nc = nc; pr.m = m; pr.maxIter = maxIter;
    pr.t.resize(size_t(nc) * m);
    pr.y.resize(size_t(nc) * m);
    pr.p0.resize(size_t(nc) * kMaxParams);
    pr.model.resize(nc);
    Rng rng(seed);
    const double T = 8.0;
    for (uint32_t c = 0; c < nc; ++c) {
        int mid = int(c % 3);
        pr.model[c] = uint32_t(mid);
        double pt[kMaxParams], pinit[kMaxParams];
        trueParams(mid, rng, pt);
        // imperfect initial guess: scale params off by up to `spread`,
        // phases/offsets shifted — LM has real work to do.
        for (int j = 0; j < kMaxParams; ++j) pinit[j] = pt[j];
        auto perturb = [&](int j, bool additive, double scale) {
            if (pcountFor(mid) <= j) return;
            if (additive)
                pinit[j] = pt[j] + rng.sym() * spread * scale;
            else
                pinit[j] = pt[j] * (1.0 + rng.sym() * spread);
        };
        if (mid == 0) {
            perturb(0, false, 1); perturb(1, false, 1);
            perturb(2, false, 1); perturb(3, true, 0.6);
            perturb(4, true, 0.1);
        } else if (mid == 1) {
            for (int j = 0; j < 5; ++j)
                perturb(j, j == 4, j == 4 ? 0.1 : 1);
        } else {
            for (int j = 0; j < 4; ++j)
                perturb(j, j == 3, j == 3 ? 0.1 : 1);
        }
        // keep time constants / frequencies / beta safely positive
        auto clampPos = [&](int j, double lo) {
            if (pcountFor(mid) > j && !(pinit[j] > lo))
                pinit[j] = lo + rng.uni() * 0.5;
        };
        if (mid == 0) { clampPos(0, 0.05); clampPos(1, 0.05); clampPos(2, 0.2); }
        if (mid == 1) { clampPos(0, 0.05); clampPos(1, 0.05); clampPos(2, 0.05); clampPos(3, 0.05); }
        if (mid == 2) { clampPos(0, 0.05); clampPos(1, 0.05); clampPos(2, 0.1); }
        for (int j = 0; j < kMaxParams; ++j)
            pr.p0[size_t(c) * kMaxParams + j] = pinit[j];

        // per-curve noise level from signal RMS
        double sig2 = 0;
        std::vector<double> clean(m);
        for (uint32_t i = 0; i < m; ++i) {
            double tt = T * double(i) / double(m - 1);
            pr.t[size_t(c) * m + i] = tt;
            clean[i] = modelEval(mid, tt, pt);
            sig2 += clean[i] * clean[i];
        }
        double sigma = noiseRel * std::sqrt(sig2 / m) + 1e-9;
        for (uint32_t i = 0; i < m; ++i) {
            double v = clean[i] + rng.sym() * std::sqrt(3.0) * sigma;
            // gaussian-ish noise via sum of 2 uniforms ~ N(0, sigma²/3)…
            // (sym() is U(-1,1): var 1/3 → scale sqrt(3)σ gives var σ²…
            //  actually var(sym)=1/3, so sym*sqrt(3)*σ has var σ². ok)
            if (outlierFrac > 0 && rng.uni() < outlierFrac)
                v += rng.sym() * 6.0 * sigma;
            pr.y[size_t(c) * m + i] = v;
        }
    }
    return pr;
}

// ─────────────────────────────────────────────────────────────────
// GPU harness (vkmini): SSBOs, one compute pipeline, batched
// descriptor writes, single command buffer with inter-dispatch
// barriers — same shape as the other p8x examples.
// ─────────────────────────────────────────────────────────────────

struct Buf {
    vkmini::Vk::Buffer b;
    template <typename T> T* as() { return static_cast<T*>(b.mapped); }
    template <typename T> const T* as() const {
        return static_cast<const T*>(b.mapped);
    }
};

struct Gpu {
    vkmini::Vk vk;
    vk::DescriptorSetLayout dsl;
    vk::DescriptorPool dpool;
    vk::PipelineLayout pl;
    Buf dummy;
    std::unordered_map<std::string, vk::UniquePipeline> pipes;
    int localSize = 64;

    static constexpr uint32_t kMaxBindings = 8;

    Buf buf(size_t bytes) {
        Buf o;
        o.b = vk.createBuffer(
            bytes,
            vk::BufferUsageFlagBits::eStorageBuffer |
                vk::BufferUsageFlagBits::eTransferSrc |
                vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            true);
        return o;
    }
    template <typename T> Buf bufFor(size_t n) { return buf(n * sizeof(T)); }
    template <typename T>
    Buf upload(std::span<const T> data) {
        Buf b = bufFor<T>(data.size());
        std::memcpy(b.b.mapped, data.data(), data.size() * sizeof(T));
        return b;
    }

    void init() {
        vk.createInstance({});
        auto devs = vk.instance->enumeratePhysicalDevices();
        if (devs.empty()) throw std::runtime_error("no Vulkan device");
        vk.phys = devs.front();
        for (auto d : devs) {
            if (d.getProperties().deviceType ==
                vk::PhysicalDeviceType::eDiscreteGpu) {
                vk.phys = d;
                break;
            }
        }
        printf("device: %s\n", vk.phys.getProperties().deviceName.data());
        const auto lim = vk.phys.getProperties().limits;
        const bool fp64 = vk.phys.getFeatures().shaderFloat64;
        printf("shaderFloat64: %s\n", fp64 ? "yes" : "NO");
        printf("maxComputeSharedMemorySize: %u KiB\n",
               lim.maxComputeSharedMemorySize / 1024);
        if (!fp64)
            throw std::runtime_error("device lacks shaderFloat64");

        // 64 threads/wg needs ~17 KiB shared; fall back to 32 (~9 KiB)
        localSize = lim.maxComputeSharedMemorySize >= 24 * 1024 ? 64 : 32;

        vk::PhysicalDeviceFeatures feat{};
        feat.setShaderFloat64(true);
        vk.createDevice({}, &feat);

        vk::DescriptorSetLayoutBinding lb{};
        lb.setDescriptorType(vk::DescriptorType::eStorageBuffer)
            .setDescriptorCount(1)
            .setStageFlags(vk::ShaderStageFlagBits::eCompute);
        std::vector<vk::DescriptorSetLayoutBinding> lbs(kMaxBindings, lb);
        for (uint32_t i = 0; i < kMaxBindings; ++i)
            lbs[i].setBinding(i);
        vk::DescriptorSetLayoutCreateInfo dsi{};
        dsi.setBindings(lbs);
        dsl = vk.device->createDescriptorSetLayout(dsi);

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer,
                                  kMaxBindings * 1024};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1024).setPoolSizes(ps);
        dpool = vk.device->createDescriptorPool(dpi);

        vk::PushConstantRange pcr{};
        pcr.setStageFlags(vk::ShaderStageFlagBits::eCompute)
            .setOffset(0).setSize(16);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(dsl).setPushConstantRanges(pcr);
        pl = vk.device->createPipelineLayout(pli);

        dummy = buf(256);
    }

    struct Dispatch {
        std::string key;
        std::string src;
        std::vector<Buf*> bufs;
        std::vector<uint8_t> pc;
        uint32_t groups;
    };

    // Pipelines are cached by key; unordered_map never invalidates
    // elements, so references stay valid.
    vk::UniquePipeline& pipeline(const Dispatch& d) {
        auto [it, inserted] = pipes.try_emplace(d.key);
        if (inserted) {
            auto mod = vk.shader(d.src.c_str(), shaderc_compute_shader,
                                 "lm.comp");
            vk::ComputePipelineCreateInfo ci{};
            ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
                .setModule(mod.get())
                .setPName("main");
            ci.setLayout(pl);
            auto res = vk.device->createComputePipelineUnique({}, ci);
            if (res.result != vk::Result::eSuccess)
                throw std::runtime_error("pipeline failed: " + d.key);
            it->second = std::move(res.value);
        }
        return it->second;
    }

    template <typename PC>
    Dispatch mk(std::string key, std::string src,
                std::vector<Buf*> bufs, const PC& pc, uint32_t groups) {
        Dispatch d;
        d.key = std::move(key);
        d.src = std::move(src);
        d.bufs = std::move(bufs);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&pc);
        d.pc.assign(p, p + sizeof(PC));
        d.groups = groups;
        return d;
    }

    void run(const std::vector<Dispatch>& ds) {
        vk.device->resetDescriptorPool(dpool, {});
        struct Prep {
            vk::UniquePipeline* pipe;
            vk::DescriptorSet set;
        };
        std::vector<Prep> prep;
        prep.reserve(ds.size());
        for (const auto& d : ds) {
            Prep p;
            p.pipe = &pipeline(d);
            vk::DescriptorSetAllocateInfo dai{};
            dai.setDescriptorPool(dpool).setSetLayouts(dsl);
            p.set = vk.device->allocateDescriptorSets(dai)[0];
            vk::WriteDescriptorSet wr[kMaxBindings]{};
            vk::DescriptorBufferInfo dbi[kMaxBindings]{};
            for (uint32_t i = 0; i < kMaxBindings; ++i) {
                Buf* b = (i < d.bufs.size()) ? d.bufs[i] : &dummy;
                dbi[i] = vk::DescriptorBufferInfo{
                    b->b.buf.get(), 0, VK_WHOLE_SIZE};
                wr[i].setDstSet(p.set)
                    .setDstBinding(i)
                    .setDescriptorType(vk::DescriptorType::eStorageBuffer)
                    .setBufferInfo(dbi[i]);
            }
            vk.device->updateDescriptorSets(
                std::span<const vk::WriteDescriptorSet>(wr), {});
            prep.push_back(std::move(p));
        }
        vk.oneTime([&](vk::CommandBuffer c) {
            for (size_t i = 0; i < ds.size(); ++i) {
                c.bindPipeline(vk::PipelineBindPoint::eCompute,
                               prep[i].pipe->get());
                c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                     pl, 0, prep[i].set, {});
                c.pushConstants(pl,
                                vk::ShaderStageFlagBits::eCompute, 0,
                                ds[i].pc.size(), ds[i].pc.data());
                c.dispatch(ds[i].groups, 1, 1);
                if (i + 1 < ds.size()) {
                    vk::MemoryBarrier mb{};
                    mb.setSrcAccessMask(vk::AccessFlagBits::eShaderWrite)
                      .setDstAccessMask(
                          vk::AccessFlagBits::eShaderRead |
                          vk::AccessFlagBits::eShaderWrite);
                    c.pipelineBarrier(
                        vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eComputeShader, {},
                        mb, {}, {});
                }
            }
        });
    }
};

// ─────────────────────────────────────────────────────────────────
// GLSL: soft-float fp64 transcendentals
//
// Vulkan GLSL gives us `double` arithmetic but NO double exp/cos/log.
// These are textbook argument-reduction + Taylor implementations —
// ~1e-16 relative accuracy, plenty for curve fitting.
// ─────────────────────────────────────────────────────────────────

const char* kTranscendentals = R"GLSL(
// e^x via k·ln2 argument reduction + Taylor + exponent-bit scaling.
double dkExp(double x) {
    if (x > 700.0) return 1.0e300;
    if (x < -700.0) return 0.0;
    const double LN2H = 6.9314718055994530942e-01;
    const double LN2L = 2.3190468138462996e-17;
    double kd = floor(x * 1.4426950408889634074 + 0.5);
    double r = x - kd * LN2H - kd * LN2L;
    double s = 1.0, term = 1.0;
    for (int i = 1; i <= 15; ++i) { term *= r / double(i); s += term; }
    // s in [~0.7, ~1.42]; add k to the IEEE exponent field — that lives
    // in the HIGH word (b.y), bits 20..30. Split sign so the uint
    // shift stays defined for negative k.
    uvec2 b = unpackDouble2x32(s);
    int ki = int(kd);
    if (ki >= 0) b.y += uint(ki) << 20;
    else         b.y -= uint(-ki) << 20;
    return packDouble2x32(b);
}

// cos(x): reduce mod 2π (hi/lo split), fold to [0, π/2] with sign,
// Taylor. Accurate to ~1e-15 for |x| up to ~1e4 — our ω·t stays small.
double dkCos(double x) {
    const double INV2PI = 1.5915494309189535e-01;
    const double TP_HI = 6.2831853071795862320e+00;
    const double TP_LO = 2.4492935982947064e-16;
    double kd = floor(x * INV2PI + 0.5);
    double r = x - kd * TP_HI - kd * TP_LO;
    double sign = 1.0;
    if (r < 0.0) r = -r;                    // cos is even
    if (r > 1.5707963267948966192) {        // π/2
        r = 3.1415926535897932385 - r;      // cos(π-r) = -cos(r)
        sign = -1.0;
    }
    // Taylor cos(r), |r| <= π/2
    double r2 = r * r, s = 1.0, term = 1.0;
    for (int i = 1; i <= 11; ++i) {
        term *= -r2 / double((2 * i - 1) * (2 * i));
        s += term;
    }
    return sign * s;
}

// ln(x), x > 0: extract binary exponent, normalize mantissa to
// [√2/2, √2], ln(m) = 2·atanh((m-1)/(m+1)) series.
double dkLn(double x) {
    if (x <= 0.0) return -1.0e300;
    uvec2 b = unpackDouble2x32(x);
    int e = int((b.y >> 20) & 0x7ffu) - 1023;
    // mantissa-only double in [1,2)
    b.y = (b.y & 0x800fffffu) | (1023u << 20);
    double m = packDouble2x32(b);
    if (m > 1.4142135623730950488) { m *= 0.5; ++e; }
    double z = (m - 1.0) / (m + 1.0);
    double z2 = z * z, s = 0.0, term = z;
    for (int i = 1; i < 20; i += 2) { s += term / double(i); term *= z2; }
    const double LN2 = 6.9314718055994530942e-01;
    return 2.0 * s + double(e) * LN2;
}
)GLSL";

// Model evaluation — must match modelEval() on the host exactly.
const char* kModel = R"GLSL(
struct P5 { double v[5]; };

double modelEval(int mid, double t, P5 p) {
    if (mid == 0) {
        double tau = p.v[1] > 1e-9 ? p.v[1] : 1e-9;
        return p.v[0] * dkExp(-t / tau) * dkCos(p.v[2] * t + p.v[3])
               + p.v[4];
    } else if (mid == 1) {
        double t1 = p.v[1] > 1e-9 ? p.v[1] : 1e-9;
        double t2 = p.v[3] > 1e-9 ? p.v[3] : 1e-9;
        return p.v[0] * dkExp(-t / t1) + p.v[2] * dkExp(-t / t2)
               + p.v[4];
    } else {
        double tau = p.v[1] > 1e-9 ? p.v[1] : 1e-9;
        double beta = p.v[2] > 0.05 ? p.v[2] : 0.05;
        double u = t / tau;
        double pw = dkExp(beta * dkLn(u > 1e-300 ? u : 1e-300));
        return p.v[0] * dkExp(-pw) + p.v[3];
    }
}
)GLSL";

// The LM kernel, split so lmKernelSrc() can inject #version/#extension
// and the LM_LOCAL workgroup-size define ahead of everything (GLSL
// requires #version to be the first directive).
const char* kKernelDecls = R"GLSL(
layout(local_size_x = LM_LOCAL) in;

layout(set = 0, binding = 0) readonly buffer TB { double t[]; } tb;
layout(set = 0, binding = 1) readonly buffer YB { double y[]; } yb;
layout(set = 0, binding = 2) readonly buffer MB { uint model[]; } mb;
layout(set = 0, binding = 3) readonly buffer PB { double pin[]; } pinb;
layout(set = 0, binding = 4) writeonly buffer OB { double pout[]; } pout;
layout(set = 0, binding = 5) writeonly buffer CB { double cost[]; } costb;
layout(set = 0, binding = 6) writeonly buffer IB { uint iters[]; } itb;

layout(push_constant) uniform PC { uint m; uint maxIter; uint p0; uint p1; } pc;

// Per-thread partials: 25 JtJ + 5 Jtr + 1 cost = 31 doubles.
shared double sPart[LM_LOCAL][31];
shared double sC2[LM_LOCAL];
shared double sP[5];    // current params (all threads read)
shared double sPt[5];   // trial params
shared uint sStatus;    // 0 = chol ok, 1 = failed
shared uint sDone;
shared uint sAccept;
)GLSL";

const char* kKernelBody = R"GLSL(

void main() {
    const uint c = gl_WorkGroupID.x;
    const uint tid = gl_LocalInvocationID.x;
    const int mid = int(mb.model[c]);
    const int P = (mid == 2) ? 4 : 5;

    for (int j = 0; j < 5; ++j) sP[j] = pinb.pin[c * 5 + j];
    if (tid == 0) { sDone = 0; sAccept = 0; }
    barrier();

    const uint m = pc.m;
    const uint maxIter = pc.maxIter;
    const uint LW = uint(LM_LOCAL);
    uint it = 0;

    // thread-0-private LM state (persists across the whole loop)
    double lambda = 1e-3, curCost = 1e300, prevCost = 1e300;
    double Ac[25], gc[5], delta[5];
    int rej = 0;

    while (it < maxIter && sDone == 0) {
        ++it;
        // ---- pass 1: numeric jacobian -> normal equations ----------
        double lA[31];
        for (int e = 0; e < 31; ++e) lA[e] = 0.0;
        double lc = 0.0;
        for (uint i = tid; i < m; i += LW) {
            uint idx = c * m + i;
            double tt = tb.t[idx];
            double yy = yb.y[idx];
            P5 p;
            for (int j = 0; j < 5; ++j) p.v[j] = sP[j];
            double f0 = modelEval(mid, tt, p);
            double r = f0 - yy;
            lc += r * r;
            double J[5];
            for (int j = 0; j < P; ++j) {
                double h = 1e-6 * max(1.0, abs(sP[j]));
                P5 pp = p;
                pp.v[j] += h;
                J[j] = (modelEval(mid, tt, pp) - f0) / h;
            }
            for (int j = 0; j < P; ++j) {
                for (int k = 0; k < P; ++k)
                    lA[j * 5 + k] += J[j] * J[k];
                lA[25 + j] += J[j] * r;
            }
        }
        lA[30] = lc;
        for (int e = 0; e < 31; ++e) sPart[tid][e] = lA[e];
        barrier();
        for (int s = LM_LOCAL / 2; s > 0; s >>= 1) {
            if (tid < uint(s))
                for (int e = 0; e < 31; ++e)
                    sPart[tid][e] += sPart[tid + s][e];
            barrier();
        }
        if (tid == 0) {
            for (int e = 0; e < 25; ++e) Ac[e] = sPart[0][e];
            for (int j = 0; j < 5; ++j) gc[j] = sPart[0][25 + j];
            curCost = sPart[0][30];
            sAccept = 0;
        }
        barrier();

        // ---- LM inner loop: reuse JtJ/Jtr, grow lambda on rejects -
        for (int tr = 0; tr < 12 && sDone == 0; ++tr) {
            if (tid == 0) {
                // Cholesky of (A + lambda*diag(A)) — serial, P <= 5.
                // !(s > eps) is also true for NaN, covering both.
                double L[5][5], d[5], y[5];
                for (int z = 0; z < 5; ++z) {
                    d[z] = 0.0; y[z] = 0.0;
                    for (int z2 = 0; z2 < 5; ++z2) L[z][z2] = 0.0;
                }
                bool ok = true;
                for (int i = 0; i < P && ok; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        double s = Ac[i * 5 + j];
                        if (i == j) {
                            double dg = Ac[i * 5 + i] > 1e-30
                                ? Ac[i * 5 + i] : 1.0;
                            s += lambda * dg;
                        }
                        for (int k = 0; k < j; ++k)
                            s -= L[i][k] * L[j][k];
                        if (i == j) {
                            if (!(s > 1e-300)) { ok = false; break; }
                            L[i][i] = sqrt(s);
                        } else {
                            L[i][j] = s / L[j][j];
                        }
                    }
                }
                if (ok) {
                    for (int i = 0; i < P; ++i) {
                        double s = -gc[i];
                        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
                        y[i] = s / L[i][i];
                    }
                    for (int i = P - 1; i >= 0; --i) {
                        double s = y[i];
                        for (int k = i + 1; k < P; ++k)
                            s -= L[k][i] * d[k];
                        d[i] = s / L[i][i];
                    }
                    for (int j = 0; j < 5; ++j) delta[j] = 0.0;
                    for (int j = 0; j < P; ++j) delta[j] = d[j];
                    sStatus = 0;
                } else {
                    sStatus = 1;
                    lambda *= 10.0;
                    ++rej;
                }
            }
            barrier();
            if (sStatus == 1) continue;

            if (tid == 0) {
                for (int j = 0; j < 5; ++j) sPt[j] = sP[j] + delta[j];
            }
            barrier();

            // trial cost at p + delta
            double lt = 0.0;
            P5 pt;
            for (int j = 0; j < 5; ++j) pt.v[j] = sPt[j];
            for (uint i = tid; i < m; i += LW) {
                uint idx = c * m + i;
                double r = modelEval(mid, tb.t[idx], pt) - yb.y[idx];
                lt += r * r;
            }
            sC2[tid] = lt;
            barrier();
            for (int s = LM_LOCAL / 2; s > 0; s >>= 1) {
                if (tid < uint(s)) sC2[tid] += sC2[tid + s];
                barrier();
            }
            double newC = sC2[0];
            if (tid == 0) {
                if (newC < curCost && !(newC != newC)) {
                    for (int j = 0; j < 5; ++j) sP[j] = sPt[j];
                    prevCost = curCost;
                    curCost = newC;
                    lambda = max(lambda * 0.1, 1e-13);
                    rej = 0;
                    sAccept = 1;
                    if (abs(prevCost - newC) <=
                        1e-12 * max(1.0, newC))
                        sDone = 1;
                } else {
                    lambda *= 10.0;
                    if (++rej >= 10 || lambda > 1e12) sDone = 1;
                }
            }
            barrier();
            if (sAccept == 1) break;   // recompute J at the new point
        }
    }

    if (tid == 0) {
        for (int j = 0; j < 5; ++j) pout.pout[c * 5 + j] = sP[j];
        costb.cost[c] = curCost;
        itb.iters[c] = it;
    }
}
)GLSL";

std::string lmKernelSrc(int local) {
    std::string s = "#version 450\n"
                    "#extension GL_ARB_gpu_shader_fp64 : require\n"
                    "#define LM_LOCAL " +
                    std::to_string(local) + "\n";
    s += kKernelDecls;
    s += kTranscendentals;
    s += kModel;
    s += kKernelBody;
    return s;
}

// ─────────────────────────────────────────────────────────────────
// GPU driver
// ─────────────────────────────────────────────────────────────────

struct FitOut {
    std::vector<double> params, cost;
    std::vector<uint32_t> iters;
};

FitOut gpuLmFit(Gpu& g, const Problem& pr, uint32_t nc, uint32_t m,
                uint32_t maxIter) {
    Buf tb = g.upload(std::span<const double>(pr.t.data(),
                                              size_t(nc) * m));
    Buf yb = g.upload(std::span<const double>(pr.y.data(),
                                              size_t(nc) * m));
    Buf mb = g.upload(std::span<const uint32_t>(pr.model.data(), nc));
    Buf pb = g.upload(std::span<const double>(pr.p0.data(),
                                              size_t(nc) * kMaxParams));
    Buf ob = g.bufFor<double>(size_t(nc) * kMaxParams);
    Buf cb = g.bufFor<double>(nc);
    Buf ib = g.bufFor<uint32_t>(nc);

    struct { uint32_t m, maxIter, p0, p1; } pc{m, maxIter, 0, 0};
    std::string src = lmKernelSrc(g.localSize);
    auto d = g.mk("lm", src, {&tb, &yb, &mb, &pb, &ob, &cb, &ib},
                  pc, nc);
    FitOut out;
    out.params.resize(size_t(nc) * kMaxParams);
    out.cost.resize(nc);
    out.iters.resize(nc);
    g.run({d});
    std::memcpy(out.params.data(), ob.b.mapped,
                out.params.size() * sizeof(double));
    std::memcpy(out.cost.data(), cb.b.mapped, nc * sizeof(double));
    std::memcpy(out.iters.data(), ib.b.mapped, nc * sizeof(uint32_t));
    return out;
}

// ─────────────────────────────────────────────────────────────────
// Modes
// ─────────────────────────────────────────────────────────────────

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

FitOut cpuLmFitAll(const Problem& pr, uint32_t nc, uint32_t m,
                   uint32_t maxIter, int nthreads) {
    FitOut out;
    out.params.resize(size_t(nc) * kMaxParams);
    out.cost.resize(nc);
    out.iters.resize(nc);
    auto worker = [&](uint32_t c0, uint32_t c1) {
        for (uint32_t c = c0; c < c1; ++c) {
            int mid = int(pr.model[c]);
            const double* t = pr.t.data() + size_t(c) * m;
            const double* y = pr.y.data() + size_t(c) * m;
            const double* p0 = pr.p0.data() + size_t(c) * kMaxParams;
            FitResult r = lmFitCpu(mid, t, y, m, p0, maxIter);
            std::memcpy(out.params.data() + size_t(c) * kMaxParams,
                        r.params, sizeof(r.params));
            out.cost[c] = r.cost;
            out.iters[c] = r.iters;
        }
    };
    if (nthreads <= 1) {
        worker(0, nc);
        return out;
    }
    std::vector<std::thread> th;
    uint32_t chunk = (nc + nthreads - 1) / nthreads;
    for (int i = 0; i < nthreads; ++i) {
        uint32_t c0 = uint32_t(i) * chunk;
        uint32_t c1 = std::min(nc, c0 + chunk);
        if (c0 >= c1) break;
        th.emplace_back(worker, c0, c1);
    }
    for (auto& t : th) t.join();
    return out;
}

int doVerify(Gpu& g) {
    const uint32_t nc = 96, m = 160, maxIter = 60;
    Problem pr = genProblem(12345, nc, m, maxIter,
                            /*noise*/0.012, /*spread*/0.18,
                            /*outliers*/0.0);
    printf("verify: %u curves x %u pts (noise 1.2%%, init off ~18%%)\n",
           nc, m);
    FitOut gpu = gpuLmFit(g, pr, nc, m, maxIter);
    FitOut cpu = cpuLmFitAll(pr, nc, m, maxIter, 1);

    int worse5 = 0, better5 = 0, nanGpu = 0;
    double maxRel = 0, sumRel = 0;
    uint64_t itGpu = 0, itCpu = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        double gc = gpu.cost[c], cc = cpu.cost[c];
        itGpu += gpu.iters[c];
        itCpu += cpu.iters[c];
        if (std::isnan(gc)) { ++nanGpu; continue; }
        double rel = std::fabs(gc - cc) / std::max(1.0, cc);
        maxRel = std::max(maxRel, rel);
        sumRel += rel;
        if (gc > cc * 1.05 + 1e-9) ++worse5;
        if (gc < cc * 0.95 - 1e-9) ++better5;
    }
    printf("cost parity: maxRel=%.3e meanRel=%.3e\n", maxRel,
           sumRel / nc);
    printf("gpu worse>5%%: %d/%u   gpu better>5%%: %d/%u   NaN: %d\n",
           worse5, nc, better5, nc, nanGpu);
    printf("avg iters: gpu=%.1f cpu=%.1f\n", double(itGpu) / nc,
           double(itCpu) / nc);

    // sanity: did fitting actually converge? median cost should be
    // far below the initial-guess cost.
    int improved = 0;
    for (uint32_t c = 0; c < nc; ++c) {
        // recompute initial cost cheaply on host for a few curves
        if (c >= 16) break;
        int mid = int(pr.model[c]);
        const double* t = pr.t.data() + size_t(c) * m;
        const double* y = pr.y.data() + size_t(c) * m;
        const double* p0 = pr.p0.data() + size_t(c) * kMaxParams;
        double c0 = 0;
        for (uint32_t i = 0; i < m; ++i) {
            double r = modelEval(mid, t[i], p0) - y[i];
            c0 += r * r;
        }
        if (gpu.cost[c] < 0.5 * c0) ++improved;
    }
    printf("converged (<50%% of init cost): %d/16 sampled\n", improved);
    bool ok = worse5 <= nc / 10 && nanGpu == 0 && improved >= 12;
    printf("%s\n", ok ? "ALL OK" : "FAIL");
    return ok ? 0 : 1;
}

int doBench(Gpu& g, uint32_t nc, uint32_t m, uint32_t maxIter) {
    // hard regime: 3% noise, ~40% init error, 1.5% outliers
    Problem pr = genProblem(777, nc, m, maxIter,
                            0.03, 0.40, 0.015);
    int nth = int(std::thread::hardware_concurrency());
    nth = std::max(1, nth);

    // warmup + GPU timing (min of 3 dispatches)
    FitOut go;
    gpuLmFit(g, pr, nc, m, maxIter);
    double best = 1e300;
    for (int r = 0; r < 3; ++r) {
        auto a = Clock::now();
        go = gpuLmFit(g, pr, nc, m, maxIter);
        best = std::min(best, ms(a, Clock::now()));
    }

    auto a1 = Clock::now();
    FitOut c1 = cpuLmFitAll(pr, nc, m, maxIter, 1);
    double t1 = ms(a1, Clock::now());

    double tn = t1;
    if (nth > 1) {
        auto an = Clock::now();
        FitOut cn = cpuLmFitAll(pr, nc, m, maxIter, nth);
        tn = ms(an, Clock::now());
    }

    // quick quality cross-check on the bench batch
    int worse = 0;
    for (uint32_t c = 0; c < nc; ++c)
        if (c1.cost[c] > 0 &&
            go.cost[c] > c1.cost[c] * 1.10 + 1e-9)
            ++worse;

    printf("BENCH nc=%u m=%u iters=%u threads=%d\n", nc, m, maxIter, nth);
    printf("  gpu      %9.2f ms\n", best);
    printf("  cpu-1T   %9.2f ms   (%.1fx vs gpu)\n", t1, t1 / best);
    if (nth > 1)
        printf("  cpu-%dT  %9.2f ms   (%.1fx vs gpu)\n", nth, tn, tn / best);
    printf("  gpu-cost worse>10%% vs cpu-1T: %d/%u\n", worse, nc);
    return 0;
}

int doDump(Gpu& g, const char* dir) {
    const uint32_t nc = 48, m = 192, maxIter = 60;
    Problem pr = genProblem(4242, nc, m, maxIter,
                            0.03, 0.40, 0.015);
    FitOut gpu = gpuLmFit(g, pr, nc, m, maxIter);
    FitOut cpu = cpuLmFitAll(pr, nc, m, maxIter, 4);

    std::filesystem::create_directories(dir);
    std::string base = std::string(dir);

    // per-point curves for the first 8 curves
    {
        std::string path = base + "/fit_curves.csv";
        FILE* f = std::fopen(path.c_str(), "w");
        std::fprintf(f, "curve,model,t,y,y_gpu,y_cpu\n");
        for (uint32_t c = 0; c < std::min(nc, 8u); ++c) {
            int mid = int(pr.model[c]);
            const double* pg = gpu.params.data() + size_t(c) * 5;
            const double* pc = cpu.params.data() + size_t(c) * 5;
            for (uint32_t i = 0; i < m; ++i) {
                double tt = pr.t[size_t(c) * m + i];
                double yg = modelEval(mid, tt, pg);
                double yc = modelEval(mid, tt, pc);
                std::fprintf(f, "%u,%d,%.6f,%.6f,%.6f,%.6f\n", c, mid,
                             tt, pr.y[size_t(c) * m + i], yg, yc);
            }
        }
        std::fclose(f);
    }
    // per-curve summary
    {
        std::string path = base + "/summary.csv";
        FILE* f = std::fopen(path.c_str(), "w");
        std::fprintf(f, "curve,model,cost_gpu,cost_cpu,iters_gpu,"
                     "iters_cpu,cost_init\n");
        for (uint32_t c = 0; c < nc; ++c) {
            int mid = int(pr.model[c]);
            const double* t = pr.t.data() + size_t(c) * m;
            const double* y = pr.y.data() + size_t(c) * m;
            const double* p0 = pr.p0.data() + size_t(c) * kMaxParams;
            double c0 = 0;
            for (uint32_t i = 0; i < m; ++i) {
                double r = modelEval(mid, t[i], p0) - y[i];
                c0 += r * r;
            }
            std::fprintf(f, "%u,%d,%.6e,%.6e,%u,%u,%.6e\n", c, mid,
                         gpu.cost[c], cpu.cost[c], gpu.iters[c],
                         cpu.iters[c], c0);
        }
        std::fclose(f);
    }
    printf("wrote %s/fit_curves.csv and %s/summary.csv\n", dir, dir);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Gpu g;
    try {
        g.init();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "init failed: %s\n", e.what());
        return 2;
    }
    if (argc >= 2 && std::string(argv[1]) == "--bench") {
        uint32_t nc = argc > 2 ? uint32_t(std::atoi(argv[2])) : 8192;
        uint32_t m = argc > 3 ? uint32_t(std::atoi(argv[3])) : 224;
        uint32_t it = argc > 4 ? uint32_t(std::atoi(argv[4])) : 60;
        return doBench(g, nc, m, it);
    }
    if (argc >= 3 && std::string(argv[1]) == "--dump")
        return doDump(g, argv[2]);
    return doVerify(g);
}
