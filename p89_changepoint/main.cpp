// SPDX-License-Identifier: CC0-1.0
//
// p89_changepoint — maximum-likelihood step-edge localization in 1D
// signals, batched in Vulkan compute. Algorithms distilled from the
// s8stab sprocket-hole detector
// (https://github.com/ulikoehler/Super8Stabilizer):
//
//   * GLRT change-point score. For candidate split c with window WB:
//       score = dir * sqrt(n1*n2/(n1+n2)) * (m2 - m1)
//     the exact ML statistic for two constant segments with unknown
//     means and equal variance under additive white gaussian noise.
//
//   * Parabolic sub-pixel interpolation: the vertex of the parabola
//     through the three samples around the score peak.
//
//   * Centroid refinement over the CONNECTED supra-threshold region
//     of the score curve: for wide/soft edges the score curve is a
//     plateau and pure argmax jumps noise-driven within it; the
//     weighted centroid of the contiguous above-threshold region
//     (expand from the peak while score > pedestal + 55% height)
//     stays centered on the plateau. The contiguity condition is the
//     crucial part: a naive centroid over the whole window includes
//     unrelated secondary structures separated by sub-threshold
//     valleys.
//
//   * Joint edge-pair scoring: for a pulse of known approximate width
//     d, rise edge candidate c and fall edge candidate c+d correspond
//     to the SAME object — score_joint(c) = score_rise(c) +
//     score_fall(c+d) is the joint likelihood. A spurious edge can
//     imitate one side of the pulse, never both at the exact width.
//
//   ./app              verify GPU vs CPU on synthetic noisy signals
//   ./app --bench [N]  throughput, N signals of length 256
//   ./app --dump DIR   write example signals + score curves as CSV
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py

#include "vkmini.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

static constexpr uint32_t kLen = 256; // signal length
static constexpr uint32_t kWB = 8;    // change-point half window
static constexpr uint32_t kNCand = kLen - 2 * kWB;

// ============================================================
//  Kernel 1: GLRT scores — one invocation per (signal, candidate).
//  scores layout per signal: [rise NCand][fall NCand]
// ============================================================
static const char* kScores = R"GLSL(
#version 460
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer Sig { float sig[]; };
layout(set = 0, binding = 1) writeonly buffer Sco { float scores[]; };

const uint LEN = 256u;
const uint WB = 8u;
const uint NCAND = 256u - 2u * 8u;

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint s = gid / NCAND;
    uint ci = gid % NCAND;
    int c = int(ci) + int(WB);
    uint base = s * LEN;
    float m1 = 0.0, m2 = 0.0;
    for (int k = c - int(WB); k <= c - 1; k++) m1 += sig[base + uint(k)];
    for (int k = c; k <= c + int(WB) - 1; k++) m2 += sig[base + uint(k)];
    m1 /= float(WB);
    m2 /= float(WB);
    float w = sqrt(float(WB) * 0.5);
    scores[s * 2u * NCAND + ci] = +w * (m2 - m1);          // rising
    scores[s * 2u * NCAND + NCAND + ci] = -w * (m2 - m1);  // falling
}
)GLSL";

// ============================================================
//  Kernel 2: analysis — one invocation per signal. Serial scan of the
//  score curves: argmax, parabolic sub-pixel, centroid refinement,
//  joint edge-pair scoring for a pulse of width kPulseW.
// ============================================================
static const char* kAnalyze = R"GLSL(
#version 460
layout(local_size_x = 64) in;
layout(set = 0, binding = 1) readonly buffer Sco { float scores[]; };
layout(set = 0, binding = 2) writeonly buffer Res { float result[]; };
layout(push_constant) uniform P { uint pulsew; };  // approx pulse width

const uint WB = 8u;
const uint NCAND = 256u - 2u * 8u;

// parabola vertex offset through y[-1], y[0], y[+1]
float parabola(float ym, float y0, float yp) {
    float den = ym - 2.0 * y0 + yp;
    if (abs(den) < 1e-9) return 0.0;
    return 0.5 * (ym - yp) / den;
}

// argmax + parabolic sub-pixel over one curve; returns position in
// candidate index space (fractional), writes peak height
float peakPos(uint base, out float peakval) {
    uint bi = 0u;
    float bv = -1e30;
    for (uint i = 0u; i < NCAND; i++) {
        float v = scores[base + i];
        if (v > bv) { bv = v; bi = i; }
    }
    peakval = bv;
    float pos = float(bi);
    if (bi > 0u && bi < NCAND - 1u)
        pos += parabola(scores[base + bi - 1u], scores[base + bi],
                        scores[base + bi + 1u]);
    return pos;
}

// Centroid refinement over the connected supra-threshold region:
// threshold = pedestal + frac*(peak - pedestal), expand from the
// argmax both ways while scores stay above it, weighted centroid of
// (score - threshold). Returns refined position in index space.
float centroidRefine(uint base, float frac) {
    uint bi = 0u;
    float bv = -1e30, ped = 1e30;
    for (uint i = 0u; i < NCAND; i++) {
        float v = scores[base + i];
        if (v > bv) { bv = v; bi = i; }
        if (v < ped) ped = v;
    }
    float thr = ped + frac * (bv - ped);
    int lo = int(bi), hi = int(bi);
    while (lo > 0 && scores[base + uint(lo - 1)] > thr) lo--;
    while (hi < int(NCAND) - 1 && scores[base + uint(hi + 1)] > thr) hi++;
    float wsum = 0.0, xsum = 0.0;
    for (int i = lo; i <= hi; i++) {
        float w = scores[base + uint(i)] - thr;
        wsum += w;
        xsum += w * float(i);
    }
    if (wsum <= 0.0) return float(bi);
    return xsum / wsum;
}

void main() {
    uint s = gl_GlobalInvocationID.x;
    uint rbase = s * 2u * NCAND;      // rise curve
    uint fbase = rbase + NCAND;       // fall curve
    uint obase = s * 8u;

    float pr, pf;
    float ra = peakPos(rbase, pr);
    float fa = peakPos(fbase, pf);

    // centroid refinement at 55% peak height (supra-threshold region)
    float rc = centroidRefine(rbase, 0.55);
    float fc = centroidRefine(fbase, 0.55);

    // ---- joint edge-pair scoring ----------------------------------
    // In candidate-index space a pulse of width Wpix spans d =
    // Wpix candidate steps. score_joint(i) = rise[i] + fall[i+d].
    // Argmax over i, then convert to absolute pixel coordinates.
    int d = int(pulsew);
    float bestj = -1e30;
    int bj = 0;
    for (int i = 0; i + d < int(NCAND); i++) {
        float j = scores[rbase + uint(i)] + scores[fbase + uint(i + d)];
        if (j > bestj) { bestj = j; bj = i; }
    }
    // parabolic refinement of the joint curve around bj
    float jpos = float(bj);
    if (bj > 0 && bj + d + 1 < int(NCAND)) {
        float jm = scores[rbase + uint(bj - 1)] + scores[fbase + uint(bj - 1 + d)];
        float j0 = scores[rbase + uint(bj)] + scores[fbase + uint(bj + d)];
        float jp = scores[rbase + uint(bj + 1)] + scores[fbase + uint(bj + 1 + d)];
        jpos += parabola(jm, j0, jp);
    }
    // positions: candidate index -> boundary coordinate is +WB;
    // pixel-center coordinate is +WB - 0.5 (see p87). Center of the
    // pulse = rise + width/2.
    float rise_pc = jpos + float(WB) - 0.5;
    float center = rise_pc + float(pulsew) * 0.5;

    result[obase + 0u] = ra + float(WB) - 0.5;  // rise argmax+parabola
    result[obase + 1u] = rc + float(WB) - 0.5;  // rise centroid
    result[obase + 2u] = fa + float(WB) - 0.5;  // fall argmax+parabola
    result[obase + 3u] = fc + float(WB) - 0.5;  // fall centroid
    result[obase + 4u] = center;                // joint pulse center
    result[obase + 5u] = pr;
    result[obase + 6u] = pf;
    result[obase + 7u] = bestj;
}
)GLSL";

// ============================================================
//  CPU reference — same algorithms, double precision, scalar.
// ============================================================
struct CpuOut {
    double ra, rc, fa, fc, center;
};

static void cpuAnalyze(const std::vector<float>& sig, uint32_t s,
                       uint32_t pulsew, CpuOut& o,
                       std::vector<float>* scoreOut = nullptr) {
    std::vector<float> rise(kNCand), fall(kNCand);
    for (uint32_t ci = 0; ci < kNCand; ++ci) {
        int c = int(ci) + int(kWB);
        double m1 = 0, m2 = 0;
        for (int k = c - int(kWB); k <= c - 1; ++k)
            m1 += sig[s * kLen + k];
        for (int k = c; k <= c + int(kWB) - 1; ++k)
            m2 += sig[s * kLen + k];
        m1 /= kWB;
        m2 /= kWB;
        double w = std::sqrt(kWB * 0.5);
        rise[ci] = float(+w * (m2 - m1));
        fall[ci] = float(-w * (m2 - m1));
    }
    if (scoreOut) {
        for (uint32_t i = 0; i < kNCand; ++i) {
            scoreOut->push_back(rise[i]);
        }
        for (uint32_t i = 0; i < kNCand; ++i) {
            scoreOut->push_back(fall[i]);
        }
    }
    auto peakPos = [&](const std::vector<float>& v) {
        uint32_t bi = 0;
        float bv = -1e30f;
        for (uint32_t i = 0; i < kNCand; ++i)
            if (v[i] > bv) { bv = v[i]; bi = i; }
        double pos = bi;
        if (bi > 0 && bi < kNCand - 1) {
            double ym = v[bi - 1], y0 = v[bi], yp = v[bi + 1];
            double den = ym - 2 * y0 + yp;
            if (std::abs(den) > 1e-9) pos += 0.5 * (ym - yp) / den;
        }
        return pos + kWB - 0.5;
    };
    auto centroid = [&](const std::vector<float>& v) {
        uint32_t bi = 0;
        float bv = -1e30f, ped = 1e30f;
        for (uint32_t i = 0; i < kNCand; ++i) {
            if (v[i] > bv) { bv = v[i]; bi = i; }
            if (v[i] < ped) ped = v[i];
        }
        double thr = ped + 0.55 * (bv - ped);
        int lo = bi, hi = bi;
        while (lo > 0 && v[lo - 1] > thr) lo--;
        while (hi < int(kNCand) - 1 && v[hi + 1] > thr) hi++;
        double wsum = 0, xsum = 0;
        for (int i = lo; i <= hi; ++i) {
            double w = v[i] - thr;
            wsum += w;
            xsum += w * i;
        }
        double pos = wsum > 0 ? xsum / wsum : double(bi);
        return pos + kWB - 0.5;
    };
    o.ra = peakPos(rise);
    o.fa = peakPos(fall);
    o.rc = centroid(rise);
    o.fc = centroid(fall);
    int d = int(pulsew);
    double bestj = -1e30;
    int bj = 0;
    for (int i = 0; i + d < int(kNCand); ++i) {
        double j = rise[i] + fall[i + d];
        if (j > bestj) { bestj = j; bj = i; }
    }
    double jpos = bj;
    if (bj > 0 && bj + d + 1 < int(kNCand)) {
        double jm = rise[bj - 1] + fall[bj - 1 + d];
        double j0 = rise[bj] + fall[bj + d];
        double jp = rise[bj + 1] + fall[bj + 1 + d];
        double den = jm - 2 * j0 + jp;
        if (std::abs(den) > 1e-9) jpos += 0.5 * (jm - jp) / den;
    }
    o.center = jpos + kWB - 0.5 + pulsew * 0.5;
}

// ============================================================
//  signal synthesis
// ============================================================
// Step edge: low level 30, high level 200, edge is a ramp of `soft`
// pixels centered at `pos`, plus gaussian noise sigma.
static void genStep(std::vector<float>& sig, uint32_t s, double pos,
                    double soft, double sigma, std::mt19937& rng) {
    std::normal_distribution<double> nd(0, sigma);
    for (uint32_t x = 0; x < kLen; ++x) {
        double d = x - pos;
        double v;
        if (d < -soft / 2)
            v = 30;
        else if (d > soft / 2)
            v = 200;
        else
            v = 30 + 170 * (d + soft / 2) / soft;
        sig[s * kLen + x] = float(v + nd(rng));
    }
}

// Pulse: bright rectangle of `width` px centered at `pos`, soft edges,
// noise — plus a BRIGHTER but narrower distractor pulse 70 px to the
// right. The distractor mimics s8stab's neighboring sprocket holes:
// independent edge argmax detection locks onto the stronger edges of
// the distractor, while joint edge-pair scoring at the correct width
// still identifies the true pulse.
static void addPulse(std::vector<float>& sig, uint32_t s, double pos,
                     double width, double soft, double amp) {
    double* tmp = nullptr; (void)tmp;
    double lo = pos - width / 2, hi = pos + width / 2;
    for (uint32_t x = 0; x < kLen; ++x) {
        double cur = sig[s * kLen + x];
        double v = 0;
        if (x >= lo - soft / 2 && x <= lo + soft / 2)
            v = amp * (x - (lo - soft / 2)) / soft;
        else if (x > lo + soft / 2 && x < hi - soft / 2)
            v = amp;
        else if (x >= hi - soft / 2 && x <= hi + soft / 2)
            v = amp * (1 - (x - (hi - soft / 2)) / soft);
        sig[s * kLen + x] = float(std::max(cur, v));
    }
}

static void genPulse(std::vector<float>& sig, uint32_t s, double pos,
                     double width, double soft, double sigma,
                     std::mt19937& rng, bool interferer) {
    for (uint32_t x = 0; x < kLen; ++x) sig[s * kLen + x] = 30;
    addPulse(sig, s, pos, width, soft, 170);
    if (interferer)
        addPulse(sig, s, pos + 70, width / 2, soft, 220);
    std::normal_distribution<double> nd(0, sigma);
    for (uint32_t x = 0; x < kLen; ++x) sig[s * kLen + x] += float(nd(rng));
}

// ============================================================
//  Vulkan host side
// ============================================================
struct Gpu {
    vkmini::Vk vm;
    vk::UniqueDescriptorSetLayout dsl;
    vk::UniquePipelineLayout pl;
    vk::UniquePipeline pScores, pAnalyze;
    vk::UniqueDescriptorPool dp;
    vk::DescriptorSet ds;
    vkmini::Vk::Buffer sigB, scoB, resB;

    void init(uint32_t n) {
        vm.createInstance({}, "p89_changepoint");
        vm.pickPhysicalDevice();
        vm.createDevice();
        auto hostvis = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
        auto ssbo = vk::BufferUsageFlagBits::eStorageBuffer;
        sigB = vm.createBuffer(vk::DeviceSize(n) * kLen * 4, ssbo,
                               hostvis, true);
        scoB = vm.createBuffer(vk::DeviceSize(n) * 2 * kNCand * 4, ssbo,
                               hostvis, true);
        resB = vm.createBuffer(vk::DeviceSize(n) * 8 * 4, ssbo, hostvis,
                               true);

        vk::DescriptorSetLayoutBinding bind[3];
        for (uint32_t i = 0; i < 3; ++i)
            bind[i]
                .setBinding(i)
                .setDescriptorType(vk::DescriptorType::eStorageBuffer)
                .setDescriptorCount(1)
                .setStageFlags(vk::ShaderStageFlagBits::eCompute);
        vk::DescriptorSetLayoutCreateInfo dli{};
        dli.setBindings(bind);
        dsl = vm.device->createDescriptorSetLayoutUnique(dli);

        vk::PushConstantRange pc{};
        pc.setStageFlags(vk::ShaderStageFlagBits::eCompute)
            .setOffset(0)
            .setSize(4);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(dsl.get()).setPushConstantRanges(pc);
        pl = vm.device->createPipelineLayoutUnique(pli);

        auto mk = [&](const char* src, const char* name) {
            auto mod = vm.shader(src, shaderc_compute_shader, name);
            vk::ComputePipelineCreateInfo ci{};
            ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
                .setModule(mod.get())
                .setPName("main");
            ci.setLayout(pl.get());
            return vm.device->createComputePipelineUnique({}, ci).value;
        };
        pScores = mk(kScores, "scores");
        pAnalyze = mk(kAnalyze, "analyze");

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 3};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        dp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(dp.get()).setSetLayouts(dsl.get());
        ds = vm.device->allocateDescriptorSets(dai).front();

        vkmini::Vk::Buffer* bufs[3] = {&sigB, &scoB, &resB};
        vk::WriteDescriptorSet wr[3];
        vk::DescriptorBufferInfo infos[3];
        for (uint32_t i = 0; i < 3; ++i) {
            infos[i] = vk::DescriptorBufferInfo(bufs[i]->buf.get(), 0,
                                                VK_WHOLE_SIZE);
            wr[i]
                .setDstSet(ds)
                .setDstBinding(i)
                .setBufferInfo(infos[i])
                .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        }
        vm.device->updateDescriptorSets(wr, {});
    }

    void run(uint32_t n, uint32_t pulsew) {
        vm.oneTime([&](vk::CommandBuffer c) {
            auto barrier = [&] {
                vk::MemoryBarrier b{};
                b.setSrcAccessMask(vk::AccessFlagBits::eShaderWrite)
                    .setDstAccessMask(vk::AccessFlagBits::eShaderRead);
                c.pipelineBarrier(
                    vk::PipelineStageFlagBits::eComputeShader,
                    vk::PipelineStageFlagBits::eComputeShader, {}, b,
                    {}, {});
            };
            c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                 pl.get(), 0, ds, {});
            c.bindPipeline(vk::PipelineBindPoint::eCompute,
                           pScores.get());
            uint32_t total = n * kNCand;
            c.dispatch((total + 127) / 128, 1, 1);
            barrier();
            c.bindPipeline(vk::PipelineBindPoint::eCompute,
                           pAnalyze.get());
            c.pushConstants(pl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, 4, &pulsew);
            c.dispatch((n + 63) / 64, 1, 1);
        });
    }
};

int main(int argc, char** argv) {
    try {
        bool bench = argc >= 2 && !strcmp(argv[1], "--bench");
        bool dump = argc >= 3 && !strcmp(argv[1], "--dump");
        uint32_t N = bench ? (argc > 2 ? atoi(argv[2]) : 4096) : 512;
        const uint32_t pulsew = 40;

        std::vector<float> sig((size_t)N * kLen);
        std::vector<double> trueRise(N), trueCenter(N);
        std::mt19937 rng(1234);

        // first half: isolated rising steps, varying softness/noise
        for (uint32_t s = 0; s < N / 2; ++s) {
            double pos = 60.0 + (s % 100) * 1.3;
            double soft = 1.0 + (s % 4) * 4;   // 1, 5, 9, 13 px ramp
            double sigma = 5.0 + (s % 3) * 10; // 5, 15, 25 noise
            genStep(sig, s, pos, soft, sigma, rng);
            trueRise[s] = pos;
            trueCenter[s] = -1;
        }
        // second half: pulses, half of them with an interferer
        for (uint32_t s = N / 2; s < N; ++s) {
            double pos = 100.0 + (s % 40) * 0.9;
            bool intf = (s % 2) == 0;
            genPulse(sig, s, pos, pulsew, 3.0, 12.0, rng, intf);
            trueRise[s] = pos - pulsew / 2.0;
            trueCenter[s] = pos;
        }

        Gpu gpu;
        gpu.init(N);
        memcpy(gpu.sigB.mapped, sig.data(), sig.size() * 4);

        if (bench) {
            for (int i = 0; i < 3; ++i) gpu.run(N, pulsew);
            auto t0 = std::chrono::steady_clock::now();
            const int iters = 20;
            for (int i = 0; i < iters; ++i) gpu.run(N, pulsew);
            double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
            printf("%u signals x %u samples: %.0f signals/s "
                   "(%.2f ms per batch of %u)\n",
                   N, kLen, N * iters / dt, dt / iters * 1000, N);
            return 0;
        }

        gpu.run(N, pulsew);
        const float* res = static_cast<const float*>(gpu.resB.mapped);

        if (dump) {
            std::filesystem::create_directory(argv[2]);
            // dump signal 0 and its score curves for plotting
            std::ofstream fs(std::string(argv[2]) + "/signal.csv");
            fs << "x,value\n";
            for (uint32_t x = 0; x < kLen; ++x)
                fs << x << "," << sig[x] << "\n";
            std::vector<float> sc;
            CpuOut co;
            cpuAnalyze(sig, 0, pulsew, co, &sc);
            std::ofstream fc(std::string(argv[2]) + "/scores.csv");
            fc << "cand,rise,fall\n";
            for (uint32_t i = 0; i < kNCand; ++i)
                fc << i << "," << sc[i] << "," << sc[kNCand + i] << "\n";
            // a pulse signal too
            uint32_t ps = N / 2;
            std::ofstream fp(std::string(argv[2]) + "/pulse.csv");
            fp << "x,value\n";
            for (uint32_t x = 0; x < kLen; ++x)
                fp << x << "," << sig[(size_t)ps * kLen + x] << "\n";
            std::vector<float> sc2;
            cpuAnalyze(sig, ps, pulsew, co, &sc2);
            std::ofstream fq(std::string(argv[2]) + "/pulse_scores.csv");
            fq << "cand,rise,fall\n";
            for (uint32_t i = 0; i < kNCand; ++i)
                fq << i << "," << sc2[i] << "," << sc2[kNCand + i]
                   << "\n";
            printf("dumped CSVs to %s\n", argv[2]);
        }

        // ---- verify GPU vs CPU, and measure detection accuracy ------
        double maxDiff = 0;
        double errA = 0, errC = 0;  // step signals: argmax vs centroid
        uint32_t nStepErr = 0;
        double errJ = 0, errInd = 0;
        uint32_t nPulse = 0, nJointBetter = 0, nIndBad = 0;
        for (uint32_t s = 0; s < N; ++s) {
            CpuOut co;
            cpuAnalyze(sig, s, pulsew, co);
            const float* r = res + s * 8;
            maxDiff = std::max(maxDiff, std::fabs(double(r[0]) - co.ra));
            maxDiff = std::max(maxDiff, std::fabs(double(r[1]) - co.rc));
            maxDiff = std::max(maxDiff, std::fabs(double(r[4]) - co.center));
            if (s < N / 2) {
                errA += std::fabs(double(r[0]) - trueRise[s]);
                errC += std::fabs(double(r[1]) - trueRise[s]);
                nStepErr++;
            } else {
                double jc = std::fabs(double(r[4]) - trueCenter[s]);
                // independent estimate: midpoint of independent edges
                double ind = (r[0] + r[2]) / 2.0;
                double ie = std::fabs(ind - trueCenter[s]);
                errJ += jc;
                errInd += ie;
                nPulse++;
                if (jc < ie - 0.3) nJointBetter++;
                if (ie > 5.0) nIndBad++;
            }
        }
        printf("GPU vs CPU reference: max diff %.4f px %s\n", maxDiff,
               maxDiff < 0.02 ? "OK" : "FAIL");
        printf("step edges:  mean err argmax %.2f px, centroid %.2f px\n",
               errA / nStepErr, errC / nStepErr);
        printf("pulses:      mean err joint %.2f px, independent %.2f px "
               "(joint better in %u/%u, independent off>5px in %u)\n",
               errJ / nPulse, errInd / nPulse, nJointBetter, nPulse,
               nIndBad);
        bool ok = maxDiff < 0.02 && errC / nStepErr <= errA / nStepErr &&
                  errJ / nPulse < errInd / nPulse;
        printf("%s\n", ok ? "ALL OK" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
