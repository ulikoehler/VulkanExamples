// SPDX-License-Identifier: CC0-1.0
//
// p87_computechain — multi-kernel compute chains in ONE command
// buffer: GPU-generated control data flowing from a reduction kernel
// into a downstream transform kernel, with no host round-trip.
//
// Distilled from the s8stab Super-8 stabilizer
// (https://github.com/ulikoehler/Super8Stabilizer), stripped to the
// mechanics: a bright vertical bar wanders horizontally in an image;
// a four-kernel chain detects its position and recenters it — the
// host never sees the intermediate data:
//
//   kernel 1  profile   image columns -> 1D mean-brightness profile
//   kernel 2  scores    GLRT change-point scores at every candidate x
//                       (rising edge + falling edge)
//   kernel 3  assemble  ONE invocation (dispatch 1,1,1): serial argmax
//                       over both score curves, parabolic sub-pixel
//                       interpolation, writes the corrective shift sx
//                       into the result buffer
//   kernel 4  shift     reads sx FROM THE RESULT BUFFER and applies a
//                       horizontal bilinear shift so the bar lands in
//                       the image center
//
// The three chain concepts on display:
//
//   * Memory barriers between compute passes. Kernel N+1 reads what
//     kernel N wrote — Vulkan does NOT order or make visible these
//     writes automatically, each dependency needs a VkMemoryBarrier
//     (SHADER_WRITE -> SHADER_READ, both stages COMPUTE_SHADER).
//
//   * The single-invocation assembly stage. Small serial epilogues
//     (argmax, sub-pixel fit, control decisions) don't deserve a
//     parallel decomposition — dispatch(1,1,1) looping over a few
//     hundred values is microseconds and avoids a multi-pass tree
//     reduction plus the host round-trip entirely.
//
//   * Shared descriptor layout. All four pipelines are created with
//     the same descriptor set layout (5 storage buffers), so ONE
//     descriptor set binds the entire chain — no re-binding between
//     kernels, no per-kernel descriptor copies. Kernels simply ignore
//     the bindings they don't use.
//
//   ./app in.pgm out.pgm        recenter the bright bar, print detections
//   ./app --selftest out.pgm    synthetic demo image, recentered
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py   (synthetic bars at known sub-pixel positions)

#include "vkmini.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

static constexpr uint32_t kWB = 6; // change-point half window

// ============================================================
//  Kernel 1: column mean profile — one invocation per column.
// ============================================================
static const char* kProfile = R"GLSL(
#version 460
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer In  { uint in_data[]; };
layout(set = 0, binding = 1) writeonly buffer Prof { float prof[]; };
layout(push_constant) uniform P { uint width, height; };

uint byte_at(uint idx) {
    return (in_data[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

void main() {
    uint x = gl_GlobalInvocationID.x;
    if (x >= width) return;
    float acc = 0.0;
    for (uint y = 0; y < height; y++)
        acc += float(byte_at(y * width + x));
    prof[x] = acc / float(height);
}
)GLSL";

// ============================================================
//  Kernel 2: GLRT change-point scores — one invocation per
//  candidate position, writes rising AND falling edge scores.
//
//  For a candidate split c: score = dir * sqrt(n1*n2/(n1+n2)) *
//  (m2 - m1), the maximum-likelihood statistic for two constant
//  segments with equal noise variance. n1 = n2 = WB here, so the
//  normalization is constant — it is kept for didactic clarity.
// ============================================================
static const char* kScores = R"GLSL(
#version 460
layout(local_size_x = 128) in;
layout(set = 0, binding = 1) readonly buffer Prof { float prof[]; };
layout(set = 0, binding = 2) writeonly buffer Sco { float scores[]; };
layout(push_constant) uniform P { uint width, height; };

void main() {
    uint i = gl_GlobalInvocationID.x;
    // candidates c in [WB, width-WB): index i maps to c = i + WB
    int c = int(i) + WBv;
    float m1 = 0.0, m2 = 0.0;
    for (int k = c - WBv; k <= c - 1; k++) m1 += prof[k];
    for (int k = c; k <= c + WBv - 1; k++) m2 += prof[k];
    m1 /= float(WBv);
    m2 /= float(WBv);
    float w = sqrt(float(WBv) * 0.5);
    scores[i]            = +w * (m2 - m1); // rising edge  (dark->bright)
    scores[i + ncand()]  = -w * (m2 - m1); // falling edge (bright->dark)
}
)GLSL";

// ============================================================
//  Kernel 3: assembly — ONE invocation. Serial argmax over both
//  score curves with border rejection, parabolic sub-pixel peak
//  interpolation, then the control decision: how far to shift the
//  image so the bar center lands on the image center.
// ============================================================
static const char* kAssemble = R"GLSL(
#version 460
layout(local_size_x = 1) in;
layout(set = 0, binding = 2) readonly buffer Sco { float scores[]; };
layout(set = 0, binding = 3) buffer Res { float result[]; };
layout(push_constant) uniform P { uint width, height; };

// argmax with parabolic sub-pixel refinement over score curve segment
float peak(uint base, uint n, out float peakval) {
    uint bi = 0;
    float bv = -1e30;
    for (uint i = 0; i < n; i++) {
        float v = scores[base + i];
        if (v > bv) { bv = v; bi = i; }
    }
    peakval = bv;
    // parabolic interpolation through (i-1,i,i+1): the vertex offset
    // from i is 0.5*(y[-1]-y[+1]) / (y[-1]-2y[0]+y[+1])
    float pos = float(bi);
    if (bi > 0u && bi < n - 1u) {
        float ym = scores[base + bi - 1u];
        float y0 = scores[base + bi];
        float yp = scores[base + bi + 1u];
        float den = ym - 2.0 * y0 + yp;
        if (abs(den) > 1e-9)
            pos += 0.5 * (ym - yp) / den;
    }
    return pos;
}

void main() {
    uint n = ncand();
    float pr, pf;
    // Coordinate-convention subtlety: a change-point candidate c whose
    // left segment ends at pixel c-1 and whose right segment starts at
    // pixel c measures an edge ON THE BOUNDARY between the two pixels —
    // 0.5 higher than the same edge expressed in pixel-center
    // coordinates. Subtracting 0.5 per edge converts the convention
    // (both edges shift identically, so the width is unaffected).
    float rise = peak(0u, n, pr) + float(WBv) - 0.5;  // absolute x
    float fall = peak(n, n, pf) + float(WBv) - 0.5;   // absolute x
    float xcenter = (rise + fall) * 0.5;
    result[0] = float(width) * 0.5 - xcenter;       // corrective shift
    result[1] = xcenter;
    result[2] = fall - rise;                        // measured bar width
    result[3] = pr;                                 // rising peak height
    result[4] = pf;                                 // falling peak height
}
)GLSL";

// ============================================================
//  Kernel 4: shift — reads result[0] written by kernel 3 in the SAME
//  command buffer and applies it. One invocation per 4-byte word.
// ============================================================
static const char* kShift = R"GLSL(
#version 460
layout(local_size_x = 128) in;
layout(set = 0, binding = 0) readonly buffer In  { uint in_data[]; };
layout(set = 0, binding = 3) readonly buffer Res { float result[]; };
layout(set = 0, binding = 4) writeonly buffer Out { uint out_data[]; };
layout(push_constant) uniform P { uint width, height; };

uint byte_at(uint idx) {
    return (in_data[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

// horizontal-only bilinear sample, pad = black outside
float samplex(float fx, uint y) {
    int x0 = int(floor(fx));
    float ax = fx - float(x0);
    float v0 = 0.0, v1 = 0.0;
    int W = int(width);
    if (x0 >= 0 && x0 < W)     v0 = float(byte_at(y * width + uint(x0)));
    if (x0 + 1 >= 0 && x0 + 1 < W) v1 = float(byte_at(y * width + uint(x0 + 1)));
    return mix(v0, v1, ax);
}

void main() {
    float sx = result[0];   // <-- GPU-generated control data
    uint gid = gl_GlobalInvocationID.x;
    uint wpr = width / 4u;
    uint y = gid / wpr;
    uint wx = gid % wpr;
    if (y >= height) return;
    uint x0 = wx * 4u;
    uint word = 0u;
    for (uint i = 0u; i < 4u; i++) {
        float v = samplex(float(x0 + i) - sx, y);
        word |= uint(clamp(v, 0.0, 255.0) + 0.5) << (i * 8u);
    }
    out_data[gid] = word;
}
)GLSL";

// The candidate-count expressions differ per shader; patch the two
// placeholders before compilation. ncand = width - 2*WB candidates,
// each at c = i + WB.
static std::string patch(const char* src, uint32_t width) {
    std::string s(src);
    uint32_t ncand = width - 2 * kWB;
    auto repl = [&](const char* what, const std::string& with) {
        for (size_t p; (p = s.find(what)) != std::string::npos;)
            s.replace(p, strlen(what), with);
    };
    repl("WBv", std::to_string(kWB));
    repl("ncand()", std::to_string(ncand) + "u");
    return s;
}

// ============================================================
//  PGM I/O (P5 binary)
// ============================================================
static std::vector<uint8_t> readPgm(const char* path, uint32_t& W,
                                    uint32_t& H) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("open ") + path);
    std::string magic;
    int w, h, mx;
    f >> magic >> w >> h >> mx;
    if (magic != "P5" || mx != 255)
        throw std::runtime_error("need binary P5 PGM, maxval 255");
    f.get();
    std::vector<uint8_t> d((size_t)w * h);
    f.read(reinterpret_cast<char*>(d.data()), d.size());
    W = w;
    H = h;
    return d;
}

static void writePgm(const char* path, const std::vector<uint8_t>& d,
                     uint32_t W, uint32_t H) {
    std::ofstream f(path, std::ios::binary);
    f << "P5\n" << W << " " << H << "\n255\n";
    f.write(reinterpret_cast<const char*>(d.data()), d.size());
}

// ============================================================
//  Vulkan host side
// ============================================================
struct Chain {
    vkmini::Vk vm;
    vk::UniqueDescriptorSetLayout dsl;
    vk::UniquePipelineLayout pl;
    vk::UniquePipeline pProfile, pScores, pAssemble, pShift;
    vk::UniqueDescriptorPool dp;
    vk::DescriptorSet ds;
    vkmini::Vk::Buffer inB, profB, scoB, resB, outB;
    uint32_t W = 0, H = 0;

    void init(uint32_t w, uint32_t h) {
        if (w % 4)
            throw std::runtime_error("width must be divisible by 4");
        W = w;
        H = h;
        vm.createInstance({}, "p87_computechain");
        vm.pickPhysicalDevice();
        vm.createDevice();

        auto hostvis = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
        auto ssbo = vk::BufferUsageFlagBits::eStorageBuffer;
        vk::DeviceSize imgBytes = vk::DeviceSize(W) * H;
        inB = vm.createBuffer(imgBytes, ssbo, hostvis, true);
        outB = vm.createBuffer(imgBytes, ssbo, hostvis, true);
        profB = vm.createBuffer(W * 4, ssbo, hostvis, true);
        uint32_t ncand = W - 2 * kWB;
        scoB = vm.createBuffer(2 * ncand * 4, ssbo, hostvis, true);
        resB = vm.createBuffer(64 * 4, ssbo, hostvis, true);

        // ONE descriptor set layout shared by all four pipelines:
        // binding 0 input, 1 profile, 2 scores, 3 result, 4 output.
        vk::DescriptorSetLayoutBinding bind[5];
        for (uint32_t i = 0; i < 5; ++i)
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
            .setSize(8);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(dsl.get()).setPushConstantRanges(pc);
        pl = vm.device->createPipelineLayoutUnique(pli);

        auto mk = [&](const char* src, const char* name) {
            auto s = patch(src, W);
            auto mod = vm.shader(s.c_str(), shaderc_compute_shader, name);
            vk::ComputePipelineCreateInfo ci{};
            ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
                .setModule(mod.get())
                .setPName("main");
            ci.setLayout(pl.get());
            return vm.device->createComputePipelineUnique({}, ci).value;
        };
        pProfile = mk(kProfile, "profile");
        pScores = mk(kScores, "scores");
        pAssemble = mk(kAssemble, "assemble");
        pShift = mk(kShift, "shift");

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 5};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        dp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(dp.get()).setSetLayouts(dsl.get());
        ds = vm.device->allocateDescriptorSets(dai).front();

        vkmini::Vk::Buffer* bufs[5] = {&inB, &profB, &scoB, &resB, &outB};
        vk::WriteDescriptorSet wr[5];
        vk::DescriptorBufferInfo infos[5];
        for (uint32_t i = 0; i < 5; ++i) {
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

    // Record the whole chain in one command buffer. `barrier` between
    // passes is the textbook compute-to-compute dependency.
    void run() {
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
            uint32_t pcv[2] = {W, H};
            auto bind = [&](vk::Pipeline p) {
                c.bindPipeline(vk::PipelineBindPoint::eCompute, p);
                c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                     pl.get(), 0, ds, {});
                c.pushConstants(pl.get(),
                                vk::ShaderStageFlagBits::eCompute, 0, 8,
                                pcv);
            };
            // 1: profile — one invocation per column
            bind(pProfile.get());
            c.dispatch((W + 127) / 128, 1, 1);
            barrier();
            // 2: scores — one invocation per candidate position
            bind(pScores.get());
            uint32_t ncand = W - 2 * kWB;
            c.dispatch((ncand + 127) / 128, 1, 1);
            barrier();
            // 3: assemble — ONE invocation does the serial epilogue
            bind(pAssemble.get());
            c.dispatch(1, 1, 1);
            barrier();
            // 4: shift — consumes result[0] produced by kernel 3
            bind(pShift.get());
            c.dispatch((W / 4 * H + 127) / 128, 1, 1);
        });
    }

    float result(unsigned i) {
        return static_cast<const float*>(resB.mapped)[i];
    }
};

// ============================================================
//  selftest image: vertical bar with smooth (sub-pixel) edges
// ============================================================
static std::vector<uint8_t> synthBar(uint32_t W, uint32_t H,
                                     double xcenter, double width,
                                     unsigned seed) {
    std::vector<uint8_t> img((size_t)W * H);
    uint32_t rng = seed ? seed : 1;
    auto noise = [&] {
        rng = rng * 1664525u + 1013904223u;
        return (rng >> 8) % 5; // 0..4
    };
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x) {
            // bar profile with ~2px smooth edges at sub-pixel position
            double d = x - xcenter;
            double edge = width / 2.0;
            double v;
            if (d < -edge - 1 || d > edge + 1)
                v = 28;
            else if (d < -edge + 1 && d > -edge - 1)
                v = 28 + (220 - 28) * (d + edge + 1) / 2.0;
            else if (d < edge - 1)
                v = 220;
            else if (d < edge + 1)
                v = 28 + (220 - 28) * (edge + 1 - d) / 2.0;
            else
                v = 28;
            img[(size_t)y * W + x] = uint8_t(v + noise());
        }
    return img;
}

int main(int argc, char** argv) {
    try {
        uint32_t W = 0, H = 0;
        std::vector<uint8_t> in;
        const char* outpath = nullptr;
        if (argc == 3 && !strcmp(argv[1], "--selftest")) {
            W = 512;
            H = 256;
            in = synthBar(W, H, 191.37, 34.0, 42);
            writePgm("selftest_in.pgm", in, W, H);
            outpath = argv[2];
        } else if (argc == 3) {
            in = readPgm(argv[1], W, H);
            outpath = argv[2];
        } else {
            fprintf(stderr,
                    "usage: ./app in.pgm out.pgm\n"
                    "       ./app --selftest out.pgm\n");
            return 2;
        }

        Chain chain;
        chain.init(W, H);
        memcpy(chain.inB.mapped, in.data(), in.size());
        chain.run();

        printf("detected: center=%.2f width=%.2f shift=%+.2f "
               "peaks rise=%.1f fall=%.1f\n",
               chain.result(1), chain.result(2), chain.result(0),
               chain.result(3), chain.result(4));

        std::vector<uint8_t> out(in.size());
        memcpy(out.data(), chain.outB.mapped, out.size());
        writePgm(outpath, out, W, H);
        printf("wrote %s\n", outpath);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
