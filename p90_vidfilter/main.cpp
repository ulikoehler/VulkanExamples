// SPDX-License-Identifier: CC0-1.0
//
// p90_vidfilter — Vulkan compute as a streaming ffmpeg filter:
// rawvideo NV12 in on stdin, processed NV12 out on stdout.
//
//   ffmpeg -i in.mp4 -f rawvideo -pix_fmt nv12 - \
//       | ./app 640 480 1.5 -0.5 \
//       | ffmpeg -y -f rawvideo -pix_fmt nv12 -s 640x480 -r 25 -i - out.mp4
//
// or with hardware acceleration on both sides (VAAPI):
//
//   ffmpeg -hwaccel vaapi -hwaccel_output_format vaapi -i in.mp4 \
//          -vf hwdownload,format=nv12 -f rawvideo -pix_fmt nv12 - \
//       | ./app 1440 1080 1.5 -0.5 \
//       | ffmpeg -y -vaapi_device /dev/dri/renderD128 \
//          -f rawvideo -pix_fmt nv12 -s 1440x1080 -r 20 -i - \
//          -vf hwupload -c:v h264_vaapi -qp 18 out.mp4
//
// Architecture (the s8stab streaming pattern):
//
//   stdin -> [reader thread]  -> full queue -> [main: GPU] -> out queue
//          -> empty pool <- [writer thread] <- stdout          |
//                  ^--------------------------------------------+
//                             buffer recycling
//
//   * The reader thread blocks on stdin — NOT the GPU loop. Frames
//     pile into a bounded pool of recycled buffers; the pool size is
//     the backpressure mechanism.
//   * The writer thread blocks on stdout pipe backpressure — again
//     not the GPU loop.
//   * The main loop per frame: memcpy into the input SSBO, one
//     submission (fence-waited), memcpy out of the output SSBO,
//     hand the buffer to the writer. GPU work overlaps pipe I/O.
//
// Two Vulkan techniques beyond the plumbing:
//
//   * HOST_CACHED-preferred memory type selection (see p88): the
//     output buffer is read by the CPU every frame — picking the
//     write-combined type here costs an order of magnitude.
//   * Persistent GPU-side state across frames: a small STATE buffer
//     survives all submissions. Kernel 1 (single invocation) copies
//     the frame counter and increments it; kernel 2 burns the value
//     as binary bars into the corner of the output — GPU-resident
//     state that never touches the host. Watch the output video:
//     the top-left corner blinks binary frame numbers.
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc -lpthread
// Verify: ./check.py   (uses ffmpeg to stream a synthetic video through)

#include "vkmini.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

// ============================================================
//  Kernel 1: state advance — single invocation. Copies the persistent
//  frame counter into the "current" readout slot, then increments.
// ============================================================
static const char* kState = R"GLSL(
#version 460
layout(local_size_x = 1) in;
layout(set = 0, binding = 2) buffer State { uint state[]; };
// state[0] = persistent frame counter (survives across submissions)
// state[1] = current-frame readout for the shift kernel
void main() {
    state[1] = state[0];
    state[0] = state[0] + 1u;
}
)GLSL";

// ============================================================
//  Kernel 2: NV12 sub-pixel shift (as in p86) + counter burn-in.
//  One invocation per 4-byte output word; plane selected by push
//  constant. Corner pixels of the luma plane are overridden with the
//  frame counter as binary bars (16 bits: rows 0-1, 8 bits per row).
// ============================================================
static const char* kShift = R"GLSL(
#version 460
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer In  { uint in_data[]; };
layout(set = 0, binding = 1) writeonly buffer Out { uint out_data[]; };
layout(set = 0, binding = 2) readonly buffer State { uint state[]; };
layout(push_constant) uniform P {
    uint plane, width, height;
    float sx, sy;
} pc;

uint byte_at(uint idx) {
    return (in_data[idx >> 2u] >> ((idx & 3u) * 8u)) & 0xFFu;
}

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

float sample_chroma(float fcx, float fcy, uint which, float padval) {
    int x0 = int(floor(fcx));
    int y0 = int(floor(fcy));
    float ax = fcx - float(x0);
    float ay = fcy - float(y0);
    int CW = int(pc.width) / 2;
    int CH = int(pc.height) / 2;
    uint rowbase = pc.width * pc.height;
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

// counter bits as binary bars: rows 0..1, columns 0..7 per row,
// bit set -> white (235), clear -> dark gray (60)
bool counter_override(uint x, uint y, out uint val) {
    if (y > 1u || x > 7u) return false;
    uint bit = y * 8u + x;           // bits 0..15 of the counter
    uint ctr = state[1];
    val = ((ctr >> bit) & 1u) != 0u ? 235u : 60u;
    return true;
}

void main() {
    uint gid = gl_GlobalInvocationID.x;
    uint words_per_row = pc.width / 4u;
    uint wy = gid / words_per_row;
    uint wx = gid % words_per_row;

    if (pc.plane == 0u) {
        if (wy >= pc.height) return;
        uint x = wx * 4u;
        uint resultv = 0u;
        for (uint i = 0u; i < 4u; i++) {
            uint px = x + i;
            uint b;
            uint cv;
            if (counter_override(px, wy, cv)) {
                b = cv;
            } else {
                float v = sample_luma(float(px) - pc.sx, float(wy) - pc.sy, 16.0);
                b = uint(clamp(v, 0.0, 255.0) + 0.5);
            }
            resultv |= b << (i * 8u);
        }
        out_data[gid] = resultv;
    } else {
        uint ch = pc.height / 2u;
        if (wy >= ch) return;
        uint bytecol = wx * 4u;
        float csx = pc.sx * 0.5;
        float csy = pc.sy * 0.5;
        uint resultv = 0u;
        for (uint i = 0u; i < 4u; i++) {
            uint bc = bytecol + i;
            float v = sample_chroma(float(bc / 2u) - csx, float(wy) - csy,
                                    bc & 1u, 128.0);
            uint b = uint(clamp(v, 0.0, 255.0) + 0.5);
            resultv |= b << (i * 8u);
        }
        out_data[pc.width * pc.height / 4u + gid] = resultv;
    }
}
)GLSL";

// ============================================================
//  bounded thread-safe buffer queue (the pool/backpressure primitive)
// ============================================================
template <typename T> struct Queue {
    std::deque<T> q;
    std::mutex m;
    std::condition_variable cv;
    bool closed = false;

    void push(T v) {
        {
            std::lock_guard g(m);
            q.push_back(std::move(v));
        }
        cv.notify_one();
    }
    // returns false when closed AND empty
    bool pop(T& out) {
        std::unique_lock l(m);
        cv.wait(l, [&] { return !q.empty() || closed; });
        if (q.empty()) return false;
        out = std::move(q.front());
        q.pop_front();
        return true;
    }
    void close() {
        {
            std::lock_guard g(m);
            closed = true;
        }
        cv.notify_all();
    }
};

// ============================================================
//  Vulkan context: input/output frame SSBOs + persistent state buffer
// ============================================================
struct Filter {
    vkmini::Vk vm;
    vk::UniqueDescriptorSetLayout dsl;
    vk::UniquePipelineLayout pl;
    vk::UniquePipeline pState, pShift;
    vk::UniqueDescriptorPool dp;
    vk::DescriptorSet ds;
    vkmini::Vk::Buffer inB, outB, stateB;
    vk::UniqueCommandPool pool;
    vk::CommandBuffer cmd;
    uint32_t W, H;

    // p88 lesson: prefer HOST_CACHED host-visible memory — the output
    // buffer is CPU-read every frame, and write-combined memory reads
    // are an order of magnitude slower.
    uint32_t pickHostType(uint32_t bits) {
        auto mem = vm.phys.getMemoryProperties();
        auto base = vk::MemoryPropertyFlagBits::eHostVisible |
                    vk::MemoryPropertyFlagBits::eHostCoherent;
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((bits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags &
                 (base | vk::MemoryPropertyFlagBits::eHostCached)) ==
                    (base | vk::MemoryPropertyFlagBits::eHostCached))
                return i;
        fprintf(stderr, "[p90] warning: no HOST_CACHED type, falling "
                        "back (readback will be slow)\n");
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            if ((bits & (1u << i)) &&
                (mem.memoryTypes[i].propertyFlags & base) == base)
                return i;
        throw std::runtime_error("no host-visible memory type");
    }

    vkmini::Vk::Buffer createHostBuf(vk::DeviceSize size) {
        vkmini::Vk::Buffer o;
        o.size = size;
        o.buf = vm.device->createBufferUnique(
            {{}, size, vk::BufferUsageFlagBits::eStorageBuffer,
             vk::SharingMode::eExclusive});
        auto req = vm.device->getBufferMemoryRequirements(o.buf.get());
        o.mem = vm.device->allocateMemoryUnique(
            {req.size, pickHostType(req.memoryTypeBits)});
        vm.device->bindBufferMemory(o.buf.get(), o.mem.get(), 0);
        o.mapped = vm.device->mapMemory(o.mem.get(), 0, size);
        return o;
    }

    void init(uint32_t w, uint32_t h) {
        W = w;
        H = h;
        vm.createInstance({}, "p90_vidfilter");
        vm.pickPhysicalDevice();
        vm.createDevice();

        vk::DeviceSize imgBytes = vk::DeviceSize(W) * H * 3 / 2;
        inB = createHostBuf(imgBytes);
        outB = createHostBuf(imgBytes);
        stateB = createHostBuf(64 * 4);
        memset(stateB.mapped, 0, 64 * 4);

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
            .setSize(5 * 4);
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
        pState = mk(kState, "state");
        pShift = mk(kShift, "shift");

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 3};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        dp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(dp.get()).setSetLayouts(dsl.get());
        ds = vm.device->allocateDescriptorSets(dai).front();

        vkmini::Vk::Buffer* bufs[3] = {&inB, &outB, &stateB};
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

    // One frame: state advance -> luma shift -> chroma shift, fence-
    // waited. The submissions are serialized per frame anyway; the
    // overlap with pipe I/O comes from the reader/writer threads.
    void runFrame(float sx, float sy) {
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
            struct {
                uint32_t plane, w, h;
                float sx, sy;
            } p = {0, W, H, sx, sy};
            // state advance (single invocation)
            c.bindPipeline(vk::PipelineBindPoint::eCompute,
                           pState.get());
            c.dispatch(1, 1, 1);
            barrier();
            // shift luma + chroma
            c.bindPipeline(vk::PipelineBindPoint::eCompute,
                           pShift.get());
            c.pushConstants(pl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(p), &p);
            c.dispatch((W * H / 4 + 63) / 64, 1, 1);
            // chroma is independent of luma — no barrier needed —
            // but it DOES read state[] written by kernel 1... only in
            // the luma pass; the chroma pass doesn't read state at
            // all, so the barrier above already covers it.
            p.plane = 1;
            c.pushConstants(pl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, sizeof(p), &p);
            c.dispatch((W * (H / 2) / 4 + 63) / 64, 1, 1);
        });
    }
};

// ============================================================
//  main: plumbing
// ============================================================
static bool readExact(int fd, uint8_t* buf, size_t n) {
    while (n) {
        ssize_t r = ::read(fd, buf, n);
        if (r <= 0) return false;
        buf += r;
        n -= size_t(r);
    }
    return true;
}

static bool writeExact(int fd, const uint8_t* buf, size_t n) {
    while (n) {
        ssize_t r = ::write(fd, buf, n);
        if (r <= 0) return false;
        buf += r;
        n -= size_t(r);
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 5) {
        fprintf(stderr,
                "usage: ./app W H sx sy   (NV12 rawvideo stdin -> stdout)\n"
                "  ffmpeg -i in.mp4 -f rawvideo -pix_fmt nv12 - | ./app 640 480 1.5 -0.5 | ...\n");
        return 2;
    }
    uint32_t W = atoi(argv[1]), H = atoi(argv[2]);
    float sx = atof(argv[3]), sy = atof(argv[4]);
    if (W % 4 || H % 2) {
        fprintf(stderr, "width %% 4 == 0 and even height required\n");
        return 2;
    }
    const size_t frameBytes = size_t(W) * H * 3 / 2;

    try {
        // Pipe-filter hygiene: stdout is the VIDEO STREAM, not a
        // console. Library banners (vkmini prints the device name to
        // stdout) would corrupt the frame bytes. Dup the real stdout
        // for frame output and send fd 1 to /dev/null — every stray
        // printf anywhere in the process then lands harmlessly.
        int outfd = dup(STDOUT_FILENO);
        int devnull = open("/dev/null", O_WRONLY);
        dup2(devnull, STDOUT_FILENO);
        close(devnull);

        Filter filt;
        filt.init(W, H);

        // buffer pool: input frames and output frames recycle separately
        constexpr int kPool = 8;
        Queue<std::vector<uint8_t>*> emptyIn, fullIn, emptyOut, fullOut;
        std::vector<std::vector<uint8_t>> poolIn(kPool), poolOut(3);
        for (auto& b : poolIn) {
            b.resize(frameBytes);
            emptyIn.push(&b);
        }
        for (auto& b : poolOut) {
            b.resize(frameBytes);
            emptyOut.push(&b);
        }

        // reader thread: stdin -> fullIn (blocks on pipe, never on GPU)
        std::thread reader([&] {
            std::vector<uint8_t>* buf;
            while (emptyIn.pop(buf)) {
                if (!readExact(STDIN_FILENO, buf->data(), frameBytes)) {
                    emptyIn.push(buf); // recycle, stream ends
                    break;
                }
                fullIn.push(buf);
            }
            fullIn.close();
        });

        // writer thread: fullOut -> stdout, then recycle
        std::thread writer([&] {
            std::vector<uint8_t>* buf;
            while (fullOut.pop(buf)) {
                if (!writeExact(outfd, buf->data(), frameBytes))
                    break; // downstream closed (ffmpeg -frames or error)
                emptyOut.push(buf);
            }
        });

        // GPU loop
        auto t0 = std::chrono::steady_clock::now();
        uint64_t frames = 0;
        std::vector<uint8_t>* in;
        while (fullIn.pop(in)) {
            std::vector<uint8_t>* out;
            if (!emptyOut.pop(out)) break; // writer died
            memcpy(filt.inB.mapped, in->data(), frameBytes);
            filt.runFrame(sx, sy);
            memcpy(out->data(), filt.outB.mapped, frameBytes);
            fullOut.push(out);
            emptyIn.push(in); // recycle input buffer
            frames++;
        }
        emptyIn.close();
        reader.join();
        fullOut.close();   // no more output frames
        writer.join();

        double dt = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
        fprintf(stderr, "[p90] %lu frames, %.1f fps\n",
                (unsigned long)frames, frames / dt);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
