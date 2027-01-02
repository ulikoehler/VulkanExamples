// SPDX-License-Identifier: CC0-1.0
//
// p92_fonttess — GPU text layout AND GPU tessellation for a stroke
// font: geometry never round-trips through the host. Companion to
// p91_fontlayout, which tessellates on the CPU — this example moves
// the entire pipeline into one command buffer:
//
//   kernel 1  LAYOUT    one invocation per text job: serial advance
//                       accumulation in integer nanometres, emits
//                       per-glyph instances (position nm, glyph id)
//   kernel 2  TESS      one invocation per glyph instance: walks the
//                       glyph's stroke polylines, extrudes every
//                       segment to a triangle quad, fills joints with
//                       triangular disk fans, allocates vertex memory
//                       with atomicAdd on a global counter
//   kernel 3  FINALIZE  ONE invocation: copies the vertex counter
//                       into a VkDrawIndirectCommand buffer
//   draw               vkCmdDrawIndirect — the vertex count itself
//                       never passes through the host
//
// The concepts on display:
//
//   * Atomic vertex-memory allocation. Instances produce different
//     triangle counts ('i' vs '@'), so the output position of each
//     quad is unknowable ahead of time. atomicAdd on a global counter
//     hands out contiguous vertex slots; for opaque non-blended
//     triangle soup the nondeterministic ORDER of slots is irrelevant.
//
//   * GPU-generated indirect draw parameters. The total vertex count
//     exists only in GPU memory; kernel 3 copies it into the indirect
//     buffer in the same command buffer, and the draw consumes it
//     without the host ever knowing how many triangles exist.
//
//   * Integer-nanometre metric chain end to end: layout positions and
//     stroke coordinates are scaled with integer round-half-away
//     arithmetic in nm; only the final rotation is floating point.
//
// Glyph data: CC0 NewStroke (vovanium), flattened SoA in fontdata.hpp.
//
//   ./app --headless out.ppm     render the demo scene offscreen
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py

#include "vkmini.hpp"
#include "fontdata.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// ============================================================
//  Shared data structures (std430-compatible, see p91)
// ============================================================
struct TextJob {
    int32_t x_nm;
    int32_t y_nm;
    int32_t size_nm;
    uint32_t flags;
    uint32_t char_base;
    uint32_t char_count;
    float angle_deg;
    uint32_t inst_base;
};

struct GlyphInstance {
    int32_t x_nm;
    int32_t y_nm;
    uint32_t glyph;
    uint32_t job;
};

static constexpr uint32_t kItalic = 1u;

// ============================================================
//  Kernel 1: layout — identical to p91 (integer nm advances)
// ============================================================
static const char* kLayout = R"GLSL(
#version 460
layout(local_size_x = 64) in;

struct TextJob {
    int x_nm, y_nm, size_nm;
    uint flags, char_base, char_count;
    float angle_deg;
    uint inst_base;
};
struct GlyphInstance { int x_nm, y_nm; uint glyph, job; };
struct GlyphRec { int advance; uint stroke_base, stroke_count, pad; };

layout(set = 0, binding = 0) readonly buffer Jobs  { TextJob jobs[]; };
layout(set = 0, binding = 1) readonly buffer Chars { uint chars[]; };
layout(set = 0, binding = 2) readonly buffer Glyphs { GlyphRec glyphs[]; };
layout(set = 0, binding = 3) writeonly buffer Inst { GlyphInstance inst[]; };

layout(push_constant) uniform P { uint nglyphs, first_cp; };

int div_round(int num, int den) {
    if (num >= 0) return (num + den / 2) / den;
    return -((-num + den / 2) / den);
}

void main() {
    uint ji = gl_GlobalInvocationID.x;
    TextJob job = jobs[ji];
    int cursor = 0;
    for (uint i = 0; i < job.char_count; i++) {
        uint cp = chars[job.char_base + i];
        uint gi = cp - first_cp;
        if (cp < first_cp || gi >= nglyphs)
            gi = 63u - first_cp;   // '?' fallback
        GlyphInstance o;
        o.x_nm = cursor;
        o.y_nm = 0;
        o.glyph = gi;
        o.job = ji;
        inst[job.inst_base + i] = o;
        cursor += div_round(glyphs[gi].advance * job.size_nm, 21);
    }
}
)GLSL";

// ============================================================
//  Kernel 2: tessellation — one invocation per glyph instance.
//
//  Every invocation walks its glyph's strokes serially (they are
//  short: max 32 segments for '@' in this font), extrudes each
//  segment to a quad and fills each internal joint with a triangle-fan
//  disk. Vertex memory is allocated with one atomicAdd per emitted
//  primitive block, not per vertex, keeping contention negligible.
// ============================================================
static const char* kTess = R"GLSL(
#version 460
layout(local_size_x = 64) in;

struct TextJob {
    int x_nm, y_nm, size_nm;
    uint flags, char_base, char_count;
    float angle_deg;
    uint inst_base;
};
struct GlyphInstance { int x_nm, y_nm; uint glyph, job; };
struct GlyphRec { int advance; uint stroke_base, stroke_count, pad; };
struct StrokeRec { uint point_base, point_count; };

layout(set = 0, binding = 0) readonly buffer Jobs  { TextJob jobs[]; };
layout(set = 0, binding = 2) readonly buffer Glyphs { GlyphRec glyphs[]; };
layout(set = 0, binding = 3) readonly buffer Inst  { GlyphInstance inst[]; };
layout(set = 0, binding = 5) readonly buffer Strokes { StrokeRec strokes[]; };
layout(set = 0, binding = 6) readonly buffer Points  { int points[]; };
layout(set = 0, binding = 7) writeonly buffer Verts  { int verts[]; };
layout(set = 0, binding = 8) buffer Cnt { uint counter[]; };

layout(push_constant) uniform P { uint nglyphs, first_cp, ninst; };

const int kJoinSlices = 16;

int div_round(int num, int den) {
    if (num >= 0) return (num + den / 2) / den;
    return -((-num + den / 2) / den);
}

vec2 unit_normal(vec2 d) {
    float len = length(d);
    if (len < 1e-9) return vec2(0.0, 1.0);
    return vec2(-d.y, d.x) / len;
}

vec2 world(vec2 p, float ca, float sa, vec2 origin) {
    return vec2(p.x * ca - p.y * sa + origin.x,
                p.x * sa + p.y * ca + origin.y);
}

void write_vertex(int vi, vec2 p) {
    verts[vi * 2]     = int(p.x);
    verts[vi * 2 + 1] = int(p.y);
}

// write one quad (2 triangles, 6 vertices) from precomputed corners
void emit_quad(int base, vec2 q0, vec2 q1, vec2 q2, vec2 q3) {
    // winding is irrelevant (no culling), order: 0,1,2  0,2,3
    write_vertex(base + 0, q0);
    write_vertex(base + 1, q1);
    write_vertex(base + 2, q2);
    write_vertex(base + 3, q0);
    write_vertex(base + 4, q2);
    write_vertex(base + 5, q3);
}

void emit_disk(int base, vec2 center, float radius, float ca, float sa,
               vec2 origin) {
    vec2 wc = world(center, ca, sa, origin);
    for (int k = 0; k < kJoinSlices; k++) {
        float a0 = 6.28318530718 * float(k) / float(kJoinSlices);
        float a1 = 6.28318530718 * float(k + 1) / float(kJoinSlices);
        vec2 p0 = world(center + vec2(cos(a0), sin(a0)) * radius,
                        ca, sa, origin);
        vec2 p1 = world(center + vec2(cos(a1), sin(a1)) * radius,
                        ca, sa, origin);
        int o = base + k * 3;
        write_vertex(o + 0, wc);
        write_vertex(o + 1, p0);
        write_vertex(o + 2, p1);
    }
}

void main() {
    uint ii = gl_GlobalInvocationID.x;
    if (ii >= ninst) return;
    GlyphInstance gi = inst[ii];
    TextJob job = jobs[gi.job];
    GlyphRec g = glyphs[gi.glyph];

    float ang = job.angle_deg * 3.14159265359 / 180.0;
    float ca = cos(ang), sa = sin(ang);
    float halfw = float(job.size_nm) / 24.0;
    bool ital = (job.flags & 1u) != 0u;
    vec2 origin = vec2(float(job.x_nm), float(job.y_nm));

    for (uint s = 0; s < g.stroke_count; s++) {
        StrokeRec st = strokes[g.stroke_base + s];
        uint n = min(st.point_count, 32u);
        if (n < 2u) continue;
        vec2 cp[32];
        for (uint p = 0; p < n; p++) {
            int ux = points[(st.point_base + p) * 2];
            int uy = points[(st.point_base + p) * 2 + 1];
            // font units -> scaled nm, glyph-local, then italic shear
            float x = float(div_round(ux * job.size_nm, 21));
            float y = float(div_round(uy * job.size_nm, 21));
            x += float(gi.x_nm);
            y += float(gi.y_nm);
            if (ital) x -= y / 8.0;
            cp[p] = vec2(x, y);
        }
        for (uint p = 0; p + 1u < n; p++) {
            vec2 no = unit_normal(cp[p + 1u] - cp[p]) * halfw;
            vec2 q0 = cp[p] + no;
            vec2 q1 = cp[p] - no;
            vec2 q2 = cp[p + 1u] - no;
            vec2 q3 = cp[p + 1u] + no;
            // allocate 6 vertices atomically and emit the segment quad
            uint base = atomicAdd(counter[0], 6u);
            emit_quad(int(base), world(q0, ca, sa, origin),
                      world(q1, ca, sa, origin),
                      world(q2, ca, sa, origin),
                      world(q3, ca, sa, origin));
        }
        for (uint p = 1u; p + 1u < n; p++) {
            uint base = atomicAdd(counter[0], uint(3 * kJoinSlices));
            emit_disk(int(base), cp[p], halfw, ca, sa, origin);
        }
    }
}
)GLSL";

// ============================================================
//  Kernel 3: finalize — ONE invocation copies the vertex counter
//  into the indirect draw command. The host never learns the count.
// ============================================================
static const char* kFinalize = R"GLSL(
#version 460
layout(local_size_x = 1) in;
layout(set = 0, binding = 8) readonly buffer Cnt { uint counter[]; };
layout(set = 0, binding = 9) writeonly buffer Ind { uint indirect[]; };
void main() {
    indirect[0] = counter[0];   // vertexCount
    indirect[1] = 1u;           // instanceCount
    indirect[2] = 0u;           // firstVertex
    indirect[3] = 0u;           // firstInstance
}
)GLSL";

// ============================================================
//  Render shaders — same vertex-pulled i32-nm scheme as p91
// ============================================================
static const char* kVert = R"GLSL(
#version 460
layout(set = 0, binding = 0) readonly buffer Verts { int v[]; };
layout(push_constant) uniform P {
    float sx, sy;
    float ox, oy;
};
void main() {
    int x = v[gl_VertexIndex * 2];
    int y = v[gl_VertexIndex * 2 + 1];
    vec2 ndc = vec2((float(x) - ox) * sx, (float(y) - oy) * sy);
    gl_Position = vec4(ndc.x - 1.0, ndc.y - 1.0, 0.0, 1.0);
}
)GLSL";

static const char* kFrag = R"GLSL(
#version 460
layout(location = 0) out vec4 col;
void main() { col = vec4(0.05, 0.05, 0.1, 1.0); }
)GLSL";

// ============================================================
//  Host side
// ============================================================
static std::vector<uint32_t> u32chars(const std::string& s) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < s.size();) {
        uint8_t c = s[i];
        if (c < 0x80) {
            out.push_back(c);
            i += 1;
        } else if ((c & 0xE0) == 0xC0) {
            out.push_back(((c & 0x1F) << 6) | (s[i + 1] & 0x3F));
            i += 2;
        } else if ((c & 0xF0) == 0xE0) {
            out.push_back(((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) |
                          (s[i + 2] & 0x3F));
            i += 3;
        } else {
            out.push_back(((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) |
                          ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F));
            i += 4;
        }
    }
    return out;
}

struct DemoText {
    std::string text;
    double x_mm, y_mm;
    double size_mm;
    uint32_t flags;
    float angle_deg;
};

int main(int argc, char** argv) {
    try {
        if (argc != 3 || strcmp(argv[1], "--headless")) {
            fprintf(stderr, "usage: ./app --headless out.ppm\n");
            return 2;
        }
        constexpr uint32_t W = 1280, H = 720;
        constexpr double PX_PER_MM = 9.0;

        std::vector<DemoText> scene = {
            {"GPU Text Layout + Tessellation", 6, 10, 5.0, 0, 0.0f},
            {"zero host round-trip for geometry", 6, 18, 2.8, 0, 0.0f},
            {"AaBbCcDdEeFfGg XxYyZz 0123456789", 6, 25, 2.8, 0, 0.0f},
            {"R1 = 10k ±5% · 25°C · µV-range", 6, 32, 2.8, 0, 0.0f},
            {"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", 6, 39, 2.8, 0, 0.0f},
            {"italic shear demo", 6, 49, 3.5, kItalic, 0.0f},
            {"rotated 30 deg", 55, 56, 3.0, 0, 30.0f},
            {"STROKE FONT", 6, 68, 4.5, 0, 0.0f},
        };

        std::vector<TextJob> jobs;
        std::vector<uint32_t> chars;
        uint32_t inst_total = 0;
        for (auto& d : scene) {
            auto cps = u32chars(d.text);
            TextJob j{};
            j.x_nm = int32_t(d.x_mm * 1e6);
            j.y_nm = int32_t(d.y_mm * 1e6);
            j.size_nm = int32_t(d.size_mm * 1e6);
            j.flags = d.flags;
            j.angle_deg = d.angle_deg;
            j.char_base = uint32_t(chars.size());
            j.char_count = uint32_t(cps.size());
            j.inst_base = inst_total;
            inst_total += j.char_count;
            chars.insert(chars.end(), cps.begin(), cps.end());
            jobs.push_back(j);
        }

        vkmini::Vk vm;
        vm.createInstance({}, "p92_fonttess");
        vm.pickPhysicalDevice();
        vm.createDevice();

        auto hostvis = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
        auto ssbo = vk::BufferUsageFlagBits::eStorageBuffer;

        uint32_t max_segments = 0, max_joints = 0;
        for (const FontGlyphRec& g : FONT_GLYPHS) {
            uint32_t segments = 0, joints = 0;
            for (uint32_t s = 0; s < g.stroke_count; ++s) {
                uint32_t n = FONT_STROKES[g.stroke_base + s].point_count;
                if (n > 1)
                    segments += n - 1;
                if (n > 2)
                    joints += n - 2;
            }
            max_segments = std::max(max_segments, segments);
            max_joints = std::max(max_joints, joints);
        }
        constexpr uint32_t kJoinSlices = 16;
        vk::DeviceSize verts_per_glyph =
            vk::DeviceSize(max_segments) * 6 +
            vk::DeviceSize(max_joints) * kJoinSlices * 3;
        vk::DeviceSize vertcap =
            vk::DeviceSize(inst_total) * verts_per_glyph * 2 * 4;

        vkmini::Vk::Buffer jobsB = vm.createBuffer(
            jobs.size() * sizeof(TextJob), ssbo, hostvis, true);
        vkmini::Vk::Buffer charsB = vm.createBuffer(chars.size() * 4, ssbo,
                                                    hostvis, true);
        vkmini::Vk::Buffer glyphsB = vm.createBuffer(sizeof(FONT_GLYPHS),
                                                     ssbo, hostvis, true);
        vkmini::Vk::Buffer instB = vm.createBuffer(
            inst_total * sizeof(GlyphInstance), ssbo, hostvis, true);
        vkmini::Vk::Buffer strokesB = vm.createBuffer(sizeof(FONT_STROKES),
                                                      ssbo, hostvis, true);
        vkmini::Vk::Buffer pointsB = vm.createBuffer(
            sizeof(FONT_POINTS) * 2, ssbo, hostvis, true);
        vkmini::Vk::Buffer vertB = vm.createBuffer(vertcap, ssbo, hostvis,
                                                   false);
        vkmini::Vk::Buffer cntB = vm.createBuffer(16, ssbo, hostvis, true);
        vkmini::Vk::Buffer indB = vm.createBuffer(
            16, ssbo | vk::BufferUsageFlagBits::eIndirectBuffer, hostvis,
            true);

        memcpy(jobsB.mapped, jobs.data(), jobs.size() * sizeof(TextJob));
        memcpy(charsB.mapped, chars.data(), chars.size() * 4);
        memcpy(glyphsB.mapped, FONT_GLYPHS, sizeof(FONT_GLYPHS));
        memcpy(strokesB.mapped, FONT_STROKES, sizeof(FONT_STROKES));
        {
            // fontdata stores int16 font units; widen to int32 for the
            // shader-side `int points[]` layout
            std::vector<int32_t> pts32(std::size(FONT_POINTS));
            for (size_t i = 0; i < pts32.size(); ++i)
                pts32[i] = FONT_POINTS[i];
            memcpy(pointsB.mapped, pts32.data(), pts32.size() * 4);
        }
        memset(cntB.mapped, 0, 16);

        // one shared descriptor set layout for all three compute
        // kernels (the p87 pattern): 10 bindings, kernels ignore the
        // ones they don't use
        vk::DescriptorSetLayoutBinding bind[10];
        for (uint32_t i = 0; i < 10; ++i)
            bind[i]
                .setBinding(i)
                .setDescriptorType(vk::DescriptorType::eStorageBuffer)
                .setDescriptorCount(1)
                .setStageFlags(vk::ShaderStageFlagBits::eCompute);
        vk::DescriptorSetLayoutCreateInfo dli{};
        dli.setBindings(bind);
        auto cdsl = vm.device->createDescriptorSetLayoutUnique(dli);

        vk::PushConstantRange pc{};
        pc.setStageFlags(vk::ShaderStageFlagBits::eCompute)
            .setOffset(0)
            .setSize(12);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(cdsl.get()).setPushConstantRanges(pc);
        auto cpl = vm.device->createPipelineLayoutUnique(pli);

        auto mk = [&](const char* src, const char* name) {
            auto mod = vm.shader(src, shaderc_compute_shader, name);
            vk::ComputePipelineCreateInfo ci{};
            ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
                .setModule(mod.get())
                .setPName("main");
            ci.setLayout(cpl.get());
            return vm.device->createComputePipelineUnique({}, ci).value;
        };
        auto pLayout = mk(kLayout, "layout");
        auto pTess = mk(kTess, "tess");
        auto pFin = mk(kFinalize, "finalize");

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 10};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        auto cdp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(cdp.get()).setSetLayouts(cdsl.get());
        auto cds = vm.device->allocateDescriptorSets(dai).front();

        vkmini::Vk::Buffer* bufs[10] = {&jobsB, &charsB, &glyphsB, &instB,
                                        &instB, &strokesB, &pointsB, &vertB,
                                        &cntB, &indB};
        vk::WriteDescriptorSet wr[10];
        vk::DescriptorBufferInfo infos[10];
        for (uint32_t i = 0; i < 10; ++i) {
            infos[i] = vk::DescriptorBufferInfo(bufs[i]->buf.get(), 0,
                                                VK_WHOLE_SIZE);
            wr[i]
                .setDstSet(cds)
                .setDstBinding(i)
                .setBufferInfo(infos[i])
                .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        }
        vm.device->updateDescriptorSets(wr, {});

        // graphics pipeline (vertex pulling, same as p91)
        vk::DescriptorSetLayoutBinding rbind{};
        rbind.setBinding(0)
            .setDescriptorType(vk::DescriptorType::eStorageBuffer)
            .setDescriptorCount(1)
            .setStageFlags(vk::ShaderStageFlagBits::eVertex);
        vk::DescriptorSetLayoutCreateInfo rdli{};
        rdli.setBindings(rbind);
        auto rdsl = vm.device->createDescriptorSetLayoutUnique(rdli);

        vk::PushConstantRange rpc{};
        rpc.setStageFlags(vk::ShaderStageFlagBits::eVertex)
            .setOffset(0)
            .setSize(16);
        vk::PipelineLayoutCreateInfo rpli{};
        rpli.setSetLayouts(rdsl.get()).setPushConstantRanges(rpc);
        auto rpl = vm.device->createPipelineLayoutUnique(rpli);

        auto vmod = vm.shader(kVert, shaderc_vertex_shader, "vert");
        auto fmod = vm.shader(kFrag, shaderc_fragment_shader, "frag");
        vk::PipelineShaderStageCreateInfo stages[2]{};
        stages[0].setStage(vk::ShaderStageFlagBits::eVertex)
            .setModule(vmod.get())
            .setPName("main");
        stages[1].setStage(vk::ShaderStageFlagBits::eFragment)
            .setModule(fmod.get())
            .setPName("main");
        vk::PipelineVertexInputStateCreateInfo vi{};
        vk::PipelineInputAssemblyStateCreateInfo ia{};
        ia.setTopology(vk::PrimitiveTopology::eTriangleList);
        vk::PipelineViewportStateCreateInfo vp{};
        vp.setViewportCount(1).setScissorCount(1);
        vk::PipelineRasterizationStateCreateInfo rs{};
        rs.setPolygonMode(vk::PolygonMode::eFill).setLineWidth(1.0f);
        vk::PipelineMultisampleStateCreateInfo ms{};
        vk::PipelineColorBlendAttachmentState cba{};
        cba.setColorWriteMask(
            vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
            vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
        vk::PipelineColorBlendStateCreateInfo cb{};
        cb.setAttachments(cba);
        vk::PipelineDynamicStateCreateInfo dyn{};
        vk::DynamicState dynstates[2] = {vk::DynamicState::eViewport,
                                         vk::DynamicState::eScissor};
        dyn.setDynamicStates(dynstates);
        vk::Format colorfmt = vk::Format::eR8G8B8A8Unorm;
        vk::PipelineRenderingCreateInfo pr{};
        pr.setColorAttachmentFormats(colorfmt);
        vk::GraphicsPipelineCreateInfo gp{};
        gp.setStages(stages)
            .setPVertexInputState(&vi)
            .setPInputAssemblyState(&ia)
            .setPViewportState(&vp)
            .setPRasterizationState(&rs)
            .setPMultisampleState(&ms)
            .setPColorBlendState(&cb)
            .setPDynamicState(&dyn)
            .setLayout(rpl.get())
            .setPNext(&pr);
        auto rpipe = vm.device->createGraphicsPipelineUnique({}, gp).value;

        vk::DescriptorPoolSize rps{vk::DescriptorType::eStorageBuffer, 1};
        vk::DescriptorPoolCreateInfo rdpi{};
        rdpi.setMaxSets(1).setPoolSizes(rps);
        auto rdp = vm.device->createDescriptorPoolUnique(rdpi);
        vk::DescriptorSetAllocateInfo rdai{};
        rdai.setDescriptorPool(rdp.get()).setSetLayouts(rdsl.get());
        auto rds = vm.device->allocateDescriptorSets(rdai).front();
        vk::DescriptorBufferInfo rbi(vertB.buf.get(), 0, VK_WHOLE_SIZE);
        vk::WriteDescriptorSet rwr{};
        rwr.setDstSet(rds)
            .setDstBinding(0)
            .setBufferInfo(rbi)
            .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        vm.device->updateDescriptorSets(rwr, {});

        vkmini::Headless head;
        head.init(vm, W, H);

        // ---- one command buffer: layout -> tess -> finalize -> draw ----
        head.render(vk::ImageLayout::eColorAttachmentOptimal,
                    [&](vk::CommandBuffer c) {
                        auto cbarrier = [&] {
                            vk::MemoryBarrier b{};
                            b.setSrcAccessMask(
                                  vk::AccessFlagBits::eShaderWrite)
                                .setDstAccessMask(
                                    vk::AccessFlagBits::eShaderRead |
                                    vk::AccessFlagBits::eIndirectCommandRead);
                            c.pipelineBarrier(
                                vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eComputeShader |
                                    vk::PipelineStageFlagBits::eDrawIndirect |
                                    vk::PipelineStageFlagBits::eVertexShader,
                                {}, b, {}, {});
                        };
                        uint32_t pcv[3] = {FONT_GLYPH_COUNT, FONT_FIRST_CP,
                                           inst_total};
                        auto bind = [&](vk::Pipeline p) {
                            c.bindPipeline(vk::PipelineBindPoint::eCompute, p);
                            c.bindDescriptorSets(
                                vk::PipelineBindPoint::eCompute, cpl.get(), 0,
                                cds, {});
                            c.pushConstants(cpl.get(),
                                            vk::ShaderStageFlagBits::eCompute,
                                            0, 12, pcv);
                        };
                        // 1: layout — one invocation per text job
                        bind(pLayout.get());
                        c.dispatch((uint32_t(jobs.size()) + 63) / 64, 1, 1);
                        cbarrier();
                        // 2: tessellation — one per glyph instance
                        bind(pTess.get());
                        c.dispatch((inst_total + 63) / 64, 1, 1);
                        cbarrier();
                        // 3: finalize indirect draw params
                        bind(pFin.get());
                        c.dispatch(1, 1, 1);
                        cbarrier();
                        // 4: render — vertex count comes from GPU memory
                        vk::RenderingAttachmentInfo att{};
                        att.setImageView(head.color.view.get())
                            .setImageLayout(
                                vk::ImageLayout::eColorAttachmentOptimal)
                            .setLoadOp(vk::AttachmentLoadOp::eClear)
                            .setStoreOp(vk::AttachmentStoreOp::eStore)
                            .setClearValue(vk::ClearValue(
                                vk::ClearColorValue(1.0f, 1.0f, 1.0f, 1.0f)));
                        vk::RenderingInfo ri{};
                        ri.setRenderArea({{0, 0}, {W, H}})
                            .setLayerCount(1)
                            .setColorAttachments(att);
                        c.beginRendering(ri);
                        c.setViewport(
                            0, vk::Viewport(0, 0, float(W), float(H), 0, 1));
                        c.setScissor(0, vk::Rect2D({0, 0}, {W, H}));
                        c.bindPipeline(vk::PipelineBindPoint::eGraphics,
                                       rpipe.get());
                        c.bindDescriptorSets(
                            vk::PipelineBindPoint::eGraphics, rpl.get(), 0,
                            rds, {});
                        double sx = 2.0 * PX_PER_MM / 1e6 / W;
                        double sy = 2.0 * PX_PER_MM / 1e6 / H;
                        float pcv2[4] = {float(sx), float(sy), 2e6f, 2e6f};
                        c.pushConstants(rpl.get(),
                                        vk::ShaderStageFlagBits::eVertex, 0,
                                        16, pcv2);
                        c.drawIndirect(indB.buf.get(), 0, 1, 0);
                        c.endRendering();
                    });

        // readback the vertex count — for the log line only; the draw
        // itself never needed it on the host
        uint32_t vcount = static_cast<const uint32_t*>(cntB.mapped)[0];
        printf("layout+tessellation on GPU: %u jobs, %u instances, "
               "%u vertices (%u triangles), zero geometry round-trips\n",
               uint32_t(jobs.size()), inst_total, vcount, vcount / 3);
        head.savePpm(argv[2]);
        printf("wrote %s\n", argv[2]);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
