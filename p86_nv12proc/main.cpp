// SPDX-License-Identifier: CC0-1.0
//
// p86_nv12proc — NV12 semi-planar video frame processing in a Vulkan
// compute shader: sub-pixel bilinear shift of luma AND subsampled
// chroma, byte-packed SSBO access, no images or samplers anywhere.
//
// NV12 is what every hardware video decoder outputs by default
// (ffmpeg `-pix_fmt nv12`, VA-API, Vulkan Video, Android). Layout in
// memory — one flat byte array:
//
//   offset 0          Y plane:  W x H bytes, one luma byte per pixel
//   offset W*H        UV plane: W x H/2 bytes, interleaved U,V pairs,
//                     one pair per 2x2 luma block (4:2:0 subsampling)
//
// Two consequences a compute kernel has to deal with:
//
//   1. Byte granularity. Vulkan storage buffers are addressed in
//      uint32 words; without the 8-bit storage extension every pixel
//      access is a word load + bit extraction, and every pixel write
//      must be assembled into a 4-byte word first. Both passes here
//      assign ONE INVOCATION PER OUTPUT WORD (4 consecutive bytes),
//      so writes never overlap and no atomics are needed. This is why
//      the frame width must be divisible by 4.
//
//   2. Subsampled chroma. The chroma plane has half the resolution in
//      both axes and two channels interleaved per sample. A shift of
//      (sx, sy) in luma coordinates is a shift of (sx/2, sy/2) in
//      chroma coordinates — otherwise the color plane would drift
//      against the brightness plane.
//
//   ./app W H in.nv12 out.nv12 sx sy   shift frame content by (sx,sy)
//                                      out(x,y) = in(x - sx, y - sy),
//                                      bilinear, pad luma=16 chroma=128
//                                      (video black / neutral)
//   ./app --bench [N] [W] [H]          N iterations throughput test
//
// Requires: width % 4 == 0, height % 2 == 0 (word packing + 4:2:0).
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py   (numpy reference, exact for integer shifts)

#include "vkmini.hpp"

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

// ============================================================
//  Shader — one invocation per 4-byte output word.
//  Pass 0 (luma): 4 consecutive Y bytes of one row.
//  Pass 1 (chroma): 4 consecutive UV bytes = 2 interleaved U,V pairs.
// ============================================================
static const char* kShift = R"GLSL(
#version 460
layout(local_size_x = 64) in;

layout(set = 0, binding = 0) readonly buffer InFrame  { uint in_data[];  };
layout(set = 0, binding = 1) writeonly buffer OutFrame { uint out_data[]; };

layout(push_constant) uniform Params {
    uint plane;    // 0 = luma, 1 = chroma
    uint width;    // luma width in pixels (= row bytes of both planes)
    uint height;   // luma height in pixels
    float sx;      // shift in LUMA coordinates (content motion)
    float sy;
} pc;

// Byte extraction from the packed uint stream — the price of not
// requiring the 8-bit storage extension: NV12 frames are byte arrays,
// Vulkan SSBOs are uint arrays.
uint byte_at(uint idx) {
    uint word = in_data[idx >> 2u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}

// Bilinear sample of the luma plane at fractional position.
// Any of the four texels outside the frame contributes the pad value
// (NOT edge clamping — outside the scan there is black, not more of
// the edge pixel).
float sample_luma(float fx, float fy, float padval) {
    int x0 = int(floor(fx));
    int y0 = int(floor(fy));
    float ax = fx - float(x0);
    float ay = fy - float(y0);
    float v00 = padval, v10 = padval, v01 = padval, v11 = padval;
    int W = int(pc.width), H = int(pc.height);
    if (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H)
        v00 = float(byte_at(uint(y0) * pc.width + uint(x0)));
    if (x0 + 1 >= 0 && x0 + 1 < W && y0 >= 0 && y0 < H)
        v10 = float(byte_at(uint(y0) * pc.width + uint(x0 + 1)));
    if (x0 >= 0 && x0 < W && y0 + 1 >= 0 && y0 + 1 < H)
        v01 = float(byte_at(uint(y0 + 1) * pc.width + uint(x0)));
    if (x0 + 1 >= 0 && x0 + 1 < W && y0 + 1 >= 0 && y0 + 1 < H)
        v11 = float(byte_at(uint(y0 + 1) * pc.width + uint(x0 + 1)));
    return mix(mix(v00, v10, ax), mix(v01, v11, ax), ay);
}

// Bilinear sample of the interleaved chroma plane. `which` selects the
// U (0) or V (1) byte of the pair at chroma sample position (cx, cy).
// Chroma sample grid is W/2 x H/2; byte offset of sample (cx,cy) in
// the UV plane is cy*width + cx*2 (+which).
float sample_chroma(float fcx, float fcy, uint which, float padval) {
    int x0 = int(floor(fcx));
    int y0 = int(floor(fcy));
    float ax = fcx - float(x0);
    float ay = fcy - float(y0);
    int CW = int(pc.width) / 2;
    int CH = int(pc.height) / 2;
    uint rowbase = pc.width * pc.height; // UV plane starts after Y
    float v00 = padval, v10 = padval, v01 = padval, v11 = padval;
    if (x0 >= 0 && x0 < CW && y0 >= 0 && y0 < CH)
        v00 = float(byte_at(rowbase + uint(y0) * pc.width + uint(x0) * 2u + which));
    if (x0 + 1 >= 0 && x0 + 1 < CW && y0 >= 0 && y0 < CH)
        v10 = float(byte_at(rowbase + uint(y0) * pc.width + uint(x0 + 1) * 2u + which));
    if (x0 >= 0 && x0 < CW && y0 + 1 >= 0 && y0 + 1 < CH)
        v01 = float(byte_at(rowbase + uint(y0 + 1) * pc.width + uint(x0) * 2u + which));
    if (x0 + 1 >= 0 && x0 + 1 < CW && y0 + 1 >= 0 && y0 + 1 < CH)
        v11 = float(byte_at(rowbase + uint(y0 + 1) * pc.width + uint(x0 + 1) * 2u + which));
    return mix(mix(v00, v10, ax), mix(v01, v11, ax), ay);
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint words_per_row = pc.width / 4u;
    uint wy = gid / words_per_row;
    uint wx = gid % words_per_row;

    if (pc.plane == 0u) {
        // ---- luma pass: rows 0..height-1, 4 luma bytes per word ----
        if (wy >= pc.height) return;
        uint x = wx * 4u;
        uint resultv = 0u;
        for (uint i = 0u; i < 4u; i++) {
            // out(x,y) = in(x - sx, y - sy): content moves by +sx,+sy
            float v = sample_luma(float(x + i) - pc.sx, float(wy) - pc.sy, 16.0);
            uint b = uint(clamp(v, 0.0, 255.0) + 0.5); // round half up
            resultv |= b << (i * 8u);
        }
        out_data[gid] = resultv;
    } else {
        // ---- chroma pass: rows 0..height/2-1, 4 UV bytes (= 2 pairs)
        uint ch = pc.height / 2u;
        if (wy >= ch) return;
        uint bytecol = wx * 4u;
        // luma shift (sx,sy) is chroma shift (sx/2, sy/2) — the chroma
        // plane has half the resolution, so the same physical motion is
        // half as many samples.
        float csx = pc.sx * 0.5;
        float csy = pc.sy * 0.5;
        uint resultv = 0u;
        for (uint i = 0u; i < 4u; i++) {
            uint bc = bytecol + i;
            uint cx = bc / 2u;      // chroma sample column
            uint which = bc & 1u;   // 0 = U byte, 1 = V byte
            float v = sample_chroma(float(cx) - csx, float(wy) - csy, which, 128.0);
            uint b = uint(clamp(v, 0.0, 255.0) + 0.5);
            resultv |= b << (i * 8u);
        }
        // chroma words live after the luma words in the output frame
        out_data[pc.width * pc.height / 4u + gid] = resultv;
    }
}
)GLSL";

// ============================================================
//  host side
// ============================================================
static std::vector<uint8_t> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(std::string("open ") + path);
    auto n = f.tellg();
    std::vector<uint8_t> d((size_t)n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(d.data()), n);
    return d;
}

static void writeFile(const char* path, const std::vector<uint8_t>& d) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(d.data()), d.size());
}

struct Nv12Ctx {
    vkmini::Vk vm;
    vk::UniqueDescriptorSetLayout dsl;
    vk::UniquePipelineLayout pl;
    vk::UniquePipeline pipe;
    vk::UniqueDescriptorPool dp;
    vk::DescriptorSet ds;
    vkmini::Vk::Buffer inBuf, outBuf;
    uint32_t W = 0, H = 0;

    void init(uint32_t w, uint32_t h) {
        W = w;
        H = h;
        vm.createInstance({}, "p86_nv12proc");
        vm.pickPhysicalDevice();
        vm.createDevice();

        // Both buffers host-visible+coherent: frames come from / go to
        // CPU pipes anyway — on unified-memory systems this is a pure
        // memcpy with no staging round-trip at all.
        vk::DeviceSize sz = vk::DeviceSize(W) * H * 3 / 2;
        auto hostvis = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
        inBuf = vm.createBuffer(sz, vk::BufferUsageFlagBits::eStorageBuffer,
                                hostvis, true);
        outBuf = vm.createBuffer(sz, vk::BufferUsageFlagBits::eStorageBuffer,
                                 hostvis, true);

        vk::DescriptorSetLayoutBinding bind[2];
        for (uint32_t i = 0; i < 2; ++i)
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
            .setSize(5 * 4);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(dsl.get()).setPushConstantRanges(pc);
        pl = vm.device->createPipelineLayoutUnique(pli);

        auto mod = vm.shader(kShift, shaderc_compute_shader, "shift");
        vk::ComputePipelineCreateInfo ci{};
        ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
            .setModule(mod.get())
            .setPName("main");
        ci.setLayout(pl.get());
        pipe = vm.device->createComputePipelineUnique({}, ci).value;

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 2};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        dp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(dp.get())
            .setSetLayouts(dsl.get());
        ds = vm.device->allocateDescriptorSets(dai).front();

        vk::DescriptorBufferInfo bi{inBuf.buf.get(), 0, VK_WHOLE_SIZE};
        vk::DescriptorBufferInfo bo{outBuf.buf.get(), 0, VK_WHOLE_SIZE};
        vk::WriteDescriptorSet wr[2];
        wr[0].setDstSet(ds).setDstBinding(0).setBufferInfo(bi)
            .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        wr[1].setDstSet(ds).setDstBinding(1).setBufferInfo(bo)
            .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        vm.device->updateDescriptorSets(wr, {});
    }

    // Upload frame, dispatch luma+chroma passes, download result.
    // The two passes write disjoint output regions and only read the
    // input — no dependency between them, hence NO barrier.
    void run(float sx, float sy) {
        vm.oneTime([&](vk::CommandBuffer c) {
            c.bindPipeline(vk::PipelineBindPoint::eCompute, pipe.get());
            c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                 pl.get(), 0, ds, {});
            struct { uint32_t plane, w, h; float sx, sy; } p;
            p.w = W; p.h = H; p.sx = sx; p.sy = sy;
            // luma pass: width*height/4 output words
            p.plane = 0;
            c.pushConstants(pl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(p), &p);
            uint32_t lumaWords = W * H / 4;
            c.dispatch((lumaWords + 63) / 64, 1, 1);
            // chroma pass: width*(height/2)/4 output words, independent
            p.plane = 1;
            c.pushConstants(pl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(p), &p);
            uint32_t chromaWords = W * (H / 2) / 4;
            c.dispatch((chromaWords + 63) / 64, 1, 1);
        });
    }
};

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && !strcmp(argv[1], "--bench")) {
            uint32_t N = argc > 2 ? atoi(argv[2]) : 100;
            uint32_t W = argc > 3 ? atoi(argv[3]) : 1920;
            uint32_t H = argc > 4 ? atoi(argv[4]) : 1080;
            Nv12Ctx ctx;
            ctx.init(W, H);
            size_t sz = size_t(W) * H * 3 / 2;
            memset(ctx.inBuf.mapped, 0x55, sz);
            // warmup
            for (int i = 0; i < 3; ++i) ctx.run(0.31f, -0.27f);
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 0; i < N; ++i) ctx.run(0.31f, -0.27f);
            double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
            double fps = N / dt;
            double mbytes = double(sz) * 2 / 1e6; // read+write
            printf("%ux%u: %.1f fps, %.1f GB/s effective traffic "
                   "(%.2f ms/frame)\n",
                   W, H, fps, mbytes * fps / 1000.0, dt / N * 1000.0);
            return 0;
        }

        if (argc != 7) {
            fprintf(stderr,
                    "usage: ./app W H in.nv12 out.nv12 sx sy\n"
                    "       ./app --bench [N] [W] [H]\n"
                    "shifts frame content by (sx,sy) with bilinear "
                    "interpolation; width%%4==0, height even\n");
            return 2;
        }
        uint32_t W = atoi(argv[1]), H = atoi(argv[2]);
        float sx = atof(argv[5]), sy = atof(argv[6]);
        if (W % 4 || H % 2) {
            fprintf(stderr, "width must be divisible by 4, height even\n");
            return 2;
        }
        auto in = readFile(argv[3]);
        size_t expect = size_t(W) * H * 3 / 2;
        if (in.size() != expect) {
            fprintf(stderr, "input size %zu != %zu (W*H*3/2)\n",
                    in.size(), expect);
            return 2;
        }

        Nv12Ctx ctx;
        ctx.init(W, H);
        memcpy(ctx.inBuf.mapped, in.data(), in.size());
        ctx.run(sx, sy);
        std::vector<uint8_t> out(in.size());
        memcpy(out.data(), ctx.outBuf.mapped, out.size());
        writeFile(argv[4], out);
        printf("shifted %ux%u by (%+.2f,%+.2f) -> %s\n", W, H, sx, sy,
               argv[4]);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
