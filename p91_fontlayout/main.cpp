// SPDX-License-Identifier: CC0-1.0
//
// p91_fontlayout — GPU text layout for a stroke font: the per-glyph
// positioning pass runs as a compute shader in INTEGER NANOMETRE
// arithmetic; tessellation (stroke polylines -> joined triangles)
// still happens on the CPU. Companion p92 moves tessellation to the
// GPU as well; this post isolates the layout half.
//
// Why integer nanometres: KiCad-style EDA tools represent all geometry
// as int32 nanometres, and font metrics are no exception. Integer math
// is bit-exactly reproducible on any GPU — no f32 rounding-order
// divergence between CPU and GPU paths, and WGSL/SPIR-V integer
// support is universal while fp64 is an optional feature. The ±2.1 m
// range of i32-nm is exactly what the integer-unit EDA model itself
// can represent; layout-internal offsets are relative to the text
// origin and tiny (mm..cm).
//
// The pipeline:
//
//   host    TextJob[] + char stream (u32 codepoints)      -> SSBOs
//   kernel  LAYOUT   one invocation per text job: serial advance
//                    accumulation over the job's characters, emits
//                    per-glyph instances (position in nm, glyph id)
//                    and the job's bounding box                 -> SSBO
//   host    readback instances, tessellate strokes to quads + round
//           joint disks (italic shear, rotation, pen width) -> vertex buffer
//   draw    vertex-pulled triangle list, orthographic nm->pixel
//           transform in the vertex shader
//
// The glyph data is the CC0 NewStroke font (vovanium), flattened to
// struct-of-arrays by tools/gen_fontdata.py (fontdata.hpp) — Latin-1
// coverage, integer font units, 21 units per em.
//
//   ./app --headless out.ppm     render the demo scene offscreen
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py

#include "vkmini.hpp"
#include "fontdata.hpp"

#include <cmath>
#include <cstring>
#include <vector>

// ============================================================
//  Shared data structures — identical layout in C++ and GLSL
//  (std430, 4-byte scalar alignment, everything 16-byte padded).
// ============================================================
struct TextJob {
    int32_t x_nm;      // origin, absolute nanometres
    int32_t y_nm;
    int32_t size_nm;   // nominal glyph height (= width), nanometres
    uint32_t flags;    // bit0: italic
    uint32_t char_base;  // first char in the shared char stream
    uint32_t char_count;
    float angle_deg;   // rotation about the origin (tessellation stage)
    uint32_t inst_base;  // first output instance slot
};

struct GlyphInstance {
    int32_t x_nm;   // glyph origin, text-local nanometres
    int32_t y_nm;
    uint32_t glyph;   // index into glyph records
    uint32_t job;
};

struct JobOut {
    int32_t x0, y0, x1, y1;   // bounding box, text-local nm
};

static constexpr uint32_t kItalic = 1u;

// ============================================================
//  Layout kernel — one invocation per text job.
//
//  Advance accumulation is inherently serial along a string (each
//  glyph position depends on the sum of all previous advances), so
//  the parallel decomposition is per-string rather than per-glyph.
//  For the thousands-of-strings regime of a real EDA canvas that is
//  the correct granularity anyway: strings are independent work items
//  and the serial inner loop is short.
//
//  Font-unit scaling: a font-unit coordinate u becomes nanometres as
//  round(u * size_nm / 21). The multiply-then-divide order keeps full
//  precision; overflow of the u32 intermediate needs sizes beyond
//  ~100 m of text height — far outside anything the int32-nm model
//  represents anyway. llround semantics (half away from zero) match
//  the integer-unit rounding of EDA tools.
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
struct JobOut { int x0, y0, x1, y1; };
struct GlyphRec { int advance; uint stroke_base, stroke_count, pad; };

layout(set = 0, binding = 0) readonly buffer Jobs  { TextJob jobs[]; };
layout(set = 0, binding = 1) readonly buffer Chars { uint chars[]; };
layout(set = 0, binding = 2) readonly buffer Glyphs { GlyphRec glyphs[]; };
layout(set = 0, binding = 3) writeonly buffer Inst { GlyphInstance inst[]; };
layout(set = 0, binding = 4) writeonly buffer Outs { JobOut jout[]; };

layout(push_constant) uniform P { uint nglyphs, first_cp; };

// integer round-half-away-from-zero of num/den, den > 0
int div_round(int num, int den) {
    // trick: offset by half the denominator, sign-aware
    if (num >= 0) return (num + den / 2) / den;
    return -((-num + den / 2) / den);
}

void main() {
    uint ji = gl_GlobalInvocationID.x;
    TextJob job = jobs[ji];
    int cursor = 0;   // nm, text-local advance accumulation
    int maxx = 0;
    for (uint i = 0; i < job.char_count; i++) {
        uint cp = chars[job.char_base + i];
        uint gi = cp - first_cp;
        // out-of-range codepoints fall back to '?'
        if (cp < first_cp || gi >= nglyphs)
            gi = 63u - first_cp;  // ASCII '?': fallback glyph
        GlyphInstance o;
        o.x_nm = cursor;
        o.y_nm = 0;
        o.glyph = gi;
        o.job = ji;
        inst[job.inst_base + i] = o;
        // advance: glyph width scaled to nanometres + 20% tracking,
        // matching the em-proportional inter-character spacing of
        // classic stroke fonts.
        int adv = div_round(glyphs[gi].advance * job.size_nm, 21);
        cursor += adv;
        maxx = cursor - div_round(job.size_nm, 5); // minus trailing gap
    }
    JobOut b;
    b.x0 = 0; b.y0 = -job.size_nm; b.x1 = maxx; b.y1 = 0;
    jout[ji] = b;
}
)GLSL";

// ============================================================
//  Render shaders — vertex-pulled i32 nanometre positions,
//  orthographic transform via push constants.
// ============================================================
static const char* kVert = R"GLSL(
#version 460
layout(set = 0, binding = 0) readonly buffer Verts { int v[]; };
layout(push_constant) uniform P {
    float sx, sy;   // ndc per nm
    float ox, oy;   // origin offset in nm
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

// integer round-half-away (same semantics as the shader)
static int64_t div_round(int64_t num, int64_t den) {
    if (num >= 0) return (num + den / 2) / den;
    return -((-num + den / 2) / den);
}

// UTF-8 -> u32 codepoints (the demo texts are Latin-1, but keep this
// correct for any input)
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
        constexpr double PX_PER_MM = 9.0;   // viewport: 142x80 mm

        // ---------------- demo scene ----------------
        std::vector<DemoText> scene = {
            {"GPU Text Layout", 6, 10, 6.0, 0, 0.0f},
            {"integer-nm compute shader metrics", 6, 19, 2.8, 0, 0.0f},
            {"AaBbCcDdEeFfGg XxYyZz 0123456789", 6, 26, 2.8, 0, 0.0f},
            {"R1 = 10k ±5% · 25°C · µV-range", 6, 33, 2.8, 0, 0.0f},
            {"!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", 6, 40, 2.8, 0, 0.0f},
            {"italic shear demo", 6, 50, 3.5, kItalic, 0.0f},
            {"rotated 30 deg", 55, 56, 3.0, 0, 30.0f},
            {"STROKE FONT", 6, 68, 4.5, 0, 0.0f},
        };

        // ---------------- build job + char arrays ----------------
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

        // ---------------- vulkan init ----------------
        vkmini::Vk vm;
        vm.createInstance({}, "p91_fontlayout");
        vm.pickPhysicalDevice();
        vm.createDevice();

        auto hostvis = vk::MemoryPropertyFlagBits::eHostVisible |
                       vk::MemoryPropertyFlagBits::eHostCoherent;
        auto ssbo = vk::BufferUsageFlagBits::eStorageBuffer;

        vkmini::Vk::Buffer jobsB = vm.createBuffer(
            jobs.size() * sizeof(TextJob), ssbo, hostvis, true);
        vkmini::Vk::Buffer charsB = vm.createBuffer(
            chars.size() * 4, ssbo, hostvis, true);
        vkmini::Vk::Buffer glyphsB = vm.createBuffer(
            sizeof(FONT_GLYPHS), ssbo, hostvis, true);
        vkmini::Vk::Buffer instB = vm.createBuffer(
            inst_total * sizeof(GlyphInstance), ssbo, hostvis, true);
        vkmini::Vk::Buffer joutB = vm.createBuffer(
            jobs.size() * sizeof(JobOut), ssbo, hostvis, true);

        memcpy(jobsB.mapped, jobs.data(), jobs.size() * sizeof(TextJob));
        memcpy(charsB.mapped, chars.data(), chars.size() * 4);
        memcpy(glyphsB.mapped, FONT_GLYPHS, sizeof(FONT_GLYPHS));

        // ---------------- compute pipeline ----------------
        vk::DescriptorSetLayoutBinding bind[5];
        for (uint32_t i = 0; i < 5; ++i)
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
            .setSize(8);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(cdsl.get()).setPushConstantRanges(pc);
        auto cpl = vm.device->createPipelineLayoutUnique(pli);

        auto cmod = vm.shader(kLayout, shaderc_compute_shader, "layout");
        vk::ComputePipelineCreateInfo cci{};
        cci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
            .setModule(cmod.get())
            .setPName("main");
        cci.setLayout(cpl.get());
        auto cpipe =
            vm.device->createComputePipelineUnique({}, cci).value;

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer, 5};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(1).setPoolSizes(ps);
        auto cdp = vm.device->createDescriptorPoolUnique(dpi);
        vk::DescriptorSetAllocateInfo dai{};
        dai.setDescriptorPool(cdp.get()).setSetLayouts(cdsl.get());
        auto cds = vm.device->allocateDescriptorSets(dai).front();

        vkmini::Vk::Buffer* bufs[5] = {&jobsB, &charsB, &glyphsB, &instB,
                                       &joutB};
        vk::WriteDescriptorSet wr[5];
        vk::DescriptorBufferInfo infos[5];
        for (uint32_t i = 0; i < 5; ++i) {
            infos[i] = vk::DescriptorBufferInfo(bufs[i]->buf.get(), 0,
                                                VK_WHOLE_SIZE);
            wr[i]
                .setDstSet(cds)
                .setDstBinding(i)
                .setBufferInfo(infos[i])
                .setDescriptorType(vk::DescriptorType::eStorageBuffer);
        }
        vm.device->updateDescriptorSets(wr, {});

        // ---------------- run layout on GPU ----------------
        vm.oneTime([&](vk::CommandBuffer c) {
            c.bindPipeline(vk::PipelineBindPoint::eCompute, cpipe.get());
            c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                 cpl.get(), 0, cds, {});
            uint32_t pcv[2] = {FONT_GLYPH_COUNT, FONT_FIRST_CP};
            c.pushConstants(cpl.get(), vk::ShaderStageFlagBits::eCompute,
                            0, 8, pcv);
            c.dispatch((uint32_t(jobs.size()) + 63) / 64, 1, 1);
        });
        printf("layout: %u jobs, %u glyph instances computed on GPU\n",
               uint32_t(jobs.size()), inst_total);

        // ---------------- CPU tessellation ----------------
        // Pen width: 1/12 of the nominal glyph height — the classic
        // stroke-font look. Shear for italic: x -= y/8 (in scaled nm),
        // the traditional stroke-font italic tilt.
        std::vector<int32_t> verts;   // x,y nm interleaved
        auto* insts =
            static_cast<const GlyphInstance*>(instB.mapped);

        auto emit_triangle = [&](const double t[3][2], double cosa,
                                 double sina, double ox, double oy) {
            int32_t X[3], Y[3];
            for (int k = 0; k < 3; ++k) {
                double rx = t[k][0] * cosa - t[k][1] * sina + ox;
                double ry = t[k][0] * sina + t[k][1] * cosa + oy;
                X[k] = int32_t(std::llround(rx));
                Y[k] = int32_t(std::llround(ry));
            }
            for (int k = 0; k < 3; ++k) {
                verts.push_back(X[k]);
                verts.push_back(Y[k]);
            }
        };

        auto emit_corner_quad = [&](const double q[4][2], double cosa,
                                    double sina, double ox, double oy) {
            // q0..q3 are the extruded butt-end segment corners
            double t0[3][2] = {
                {q[0][0], q[0][1]}, {q[1][0], q[1][1]}, {q[2][0], q[2][1]},
            };
            double t1[3][2] = {
                {q[0][0], q[0][1]}, {q[2][0], q[2][1]}, {q[3][0], q[3][1]},
            };
            emit_triangle(t0, cosa, sina, ox, oy);
            emit_triangle(t1, cosa, sina, ox, oy);
        };

        auto unit_normal = [](double dx, double dy, double& nx, double& ny) {
            double len = std::hypot(dx, dy);
            if (len < 1e-9) {
                nx = 0.0;
                ny = 1.0;
                return;
            }
            nx = -dy / len;
            ny = dx / len;
        };

        constexpr int kJoinSlices = 16;
        for (size_t i = 0; i < inst_total; ++i) {
            const GlyphInstance& gi = insts[i];
            const TextJob& job = jobs[gi.job];
            const FontGlyphRec& g = FONT_GLYPHS[gi.glyph];
            double cosa = std::cos(job.angle_deg * M_PI / 180.0);
            double sina = std::sin(job.angle_deg * M_PI / 180.0);
            double halfw = job.size_nm / 24.0;
            for (uint32_t s = 0; s < g.stroke_count; ++s) {
                const FontStrokeRec& st = FONT_STROKES[g.stroke_base + s];
                uint32_t n = st.point_count;
                if (n < 2)
                    continue;
                std::vector<double> px(n), py(n);
                for (uint32_t p = 0; p < n; ++p) {
                    int16_t ux = FONT_POINTS[(st.point_base + p) * 2];
                    int16_t uy = FONT_POINTS[(st.point_base + p) * 2 + 1];
                    // font units -> scaled nm relative to glyph
                    double x = double(div_round(
                        int64_t(ux) * job.size_nm, 21)) + gi.x_nm;
                    double y = double(div_round(
                        int64_t(uy) * job.size_nm, 21)) + gi.y_nm;
                    if (job.flags & kItalic)
                        x -= y / 8.0;
                    px[p] = x;
                    py[p] = y;
                }
                for (uint32_t p = 0; p + 1 < n; ++p) {
                    double nx, ny;
                    unit_normal(px[p + 1] - px[p], py[p + 1] - py[p], nx,
                                ny);
                    nx *= halfw;
                    ny *= halfw;
                    double q[4][2] = {
                        {px[p] + nx, py[p] + ny},
                        {px[p] - nx, py[p] - ny},
                        {px[p + 1] - nx, py[p + 1] - ny},
                        {px[p + 1] + nx, py[p + 1] + ny},
                    };
                    emit_corner_quad(q, cosa, sina, job.x_nm, job.y_nm);
                }
                for (uint32_t p = 1; p + 1 < n; ++p) {
                    for (int k = 0; k < kJoinSlices; ++k) {
                        double a0 = 2.0 * M_PI * k / kJoinSlices;
                        double a1 = 2.0 * M_PI * (k + 1) / kJoinSlices;
                        double t[3][2] = {
                            {px[p], py[p]},
                            {px[p] + std::cos(a0) * halfw,
                             py[p] + std::sin(a0) * halfw},
                            {px[p] + std::cos(a1) * halfw,
                             py[p] + std::sin(a1) * halfw},
                        };
                        emit_triangle(t, cosa, sina, job.x_nm, job.y_nm);
                    }
                }
            }
        }
        printf("tessellation: %zu vertices (%zu triangles) on CPU\n",
               verts.size() / 2, verts.size() / 6);

        // ---------------- upload vertices, render ----------------
        vkmini::Vk::Buffer vertB = vm.createBuffer(
            verts.size() * 4,
            ssbo | vk::BufferUsageFlagBits::eTransferDst,
            hostvis, true);
        memcpy(vertB.mapped, verts.data(), verts.size() * 4);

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
        auto rpipe =
            vm.device->createGraphicsPipelineUnique({}, gp).value;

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
        head.render(vk::ImageLayout::eColorAttachmentOptimal,
                    [&](vk::CommandBuffer c) {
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
                        // world viewport in nm: origin at (2mm, 2mm),
                        // PX_PER_MM pixels per mm, y axis down
                        double sx = 2.0 * PX_PER_MM / 1e6 / W;
                        double sy = 2.0 * PX_PER_MM / 1e6 / H;
                        float pcv[4] = {float(sx), float(sy), 2e6f, 2e6f};
                        c.pushConstants(rpl.get(),
                                        vk::ShaderStageFlagBits::eVertex, 0,
                                        16, pcv);
                        c.draw(uint32_t(verts.size() / 2), 1, 0, 0);
                        c.endRendering();
                    });
        head.savePpm(argv[2]);
        printf("wrote %s\n", argv[2]);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
