// SPDX-License-Identifier: CC0-1.0
//
// p88_memtypes — Vulkan memory types decoded and benchmarked: why
// HOST_CACHED matters enormously for host-visible buffers.
//
// The motivation, measured on the s8stab Super-8 stabilizer
// (https://github.com/ulikoehler/Super8Stabilizer): selecting a
// HOST_CACHED host-visible memory type instead of the first
// HOST_VISIBLE one doubled end-to-end throughput (38 -> 78 fps),
// because CPU reads of uncached write-combined memory are ~10x
// slower than cached reads.
//
// What the flags actually mean for a HOST_VISIBLE buffer:
//
//   HOST_CACHED    host accesses go through the CPU cache hierarchy.
//                  Without it the memory is write-combined: writes
//                  are fine (they're aggregated in WC buffers), but
//                  READS bypass the cache entirely and hit the bus
//                  per transaction — an order of magnitude slower.
//   HOST_COHERENT  host and device see each other's writes without
//                  explicit flush/invalidate. Absent this flag you
//                  must vkFlushMappedMemoryRanges after writing and
//                  vkInvalidateMappedMemoryRanges before reading.
//
//   ./app              enumerate types + benchmark all HOST_VISIBLE ones
//   ./app --size MB    benchmark buffer size (default 64 MiB)
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
// Verify: ./check.py

#include "vkmini.hpp"

#include <chrono>
#include <cstring>
#include <vector>

static std::string flagString(vk::MemoryPropertyFlags f) {
    std::string s;
    auto add = [&](vk::MemoryPropertyFlags b, const char* n) {
        if (f & b) {
            if (!s.empty()) s += "|";
            s += n;
        }
    };
    using mp = vk::MemoryPropertyFlagBits;
    add(mp::eDeviceLocal, "DEV_LOCAL");
    add(mp::eHostVisible, "HOST_VIS");
    add(mp::eHostCoherent, "COHERENT");
    add(mp::eHostCached, "CACHED");
    add(mp::eLazilyAllocated, "LAZY");
    return s.empty() ? std::string("-") : s;
}

int main(int argc, char** argv) {
    try {
        size_t mib = 64;
        for (int i = 1; i < argc; ++i)
            if (!strcmp(argv[i], "--size") && i + 1 < argc)
                mib = atoi(argv[++i]);
        size_t bytes = mib * 1024 * 1024;

        vkmini::Vk vm;
        vm.createInstance({}, "p88_memtypes");
        vm.pickPhysicalDevice();
        vm.createDevice();

        auto mem = vm.phys.getMemoryProperties();

        // ---- enumerate -------------------------------------------------
        printf("\nheaps:\n");
        for (uint32_t i = 0; i < mem.memoryHeapCount; ++i)
            printf("  heap %u: %llu MB%s\n", i,
                   (unsigned long long)(mem.memoryHeaps[i].size >> 20),
                   (mem.memoryHeaps[i].flags &
                    vk::MemoryHeapFlagBits::eDeviceLocal)
                       ? " (device-local)"
                       : "");
        printf("\nmemory types:\n");
        for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
            printf("  type %2u: heap %u  %s\n", i,
                   mem.memoryTypes[i].heapIndex,
                   flagString(mem.memoryTypes[i].propertyFlags).c_str());

        // ---- benchmark every HOST_VISIBLE type -------------------------
        printf("\nbenchmark: %zu MiB per type, host memcpy bandwidth\n",
               mib);
        printf("%-6s %-32s %12s %12s\n", "type", "flags", "write GB/s",
               "read GB/s");

        std::vector<uint8_t> src(bytes, 0xAB), dst(bytes);
        // The trap: plain HOST_VIS|COHERENT types without CACHED and
        // without DEV_LOCAL are write-combined — fine for writes,
        // catastrophic for reads. (DEV_LOCAL host-visible types on
        // unified-memory systems are cacheable system memory in
        // practice, which is why they read fast despite no CACHED bit.)
        double bestCachedRead = 0, wcRead = 0;

        for (uint32_t t = 0; t < mem.memoryTypeCount; ++t) {
            auto fl = mem.memoryTypes[t].propertyFlags;
            if (!(fl & vk::MemoryPropertyFlagBits::eHostVisible))
                continue;

            // allocate raw memory of exactly this type — createBuffer
            // picks types by mask, so we go through vkAllocateMemory
            // with a dedicated bufferless allocation. Non-coherent
            // types are benchmarked with proper flush/invalidate.
            vk::MemoryAllocateInfo ai{};
            ai.setAllocationSize(bytes).setMemoryTypeIndex(t);
            vk::UniqueDeviceMemory dm;
            try {
                dm = vm.device->allocateMemoryUnique(ai);
            } catch (...) {
                printf("%-6u %-32s %12s %12s\n", t,
                       flagString(fl).c_str(), "alloc", "failed");
                continue;
            }
            void* p = vm.device->mapMemory(dm.get(), 0, bytes);
            bool coherent =
                bool(fl & vk::MemoryPropertyFlagBits::eHostCoherent);
            bool cached = bool(fl & vk::MemoryPropertyFlagBits::eHostCached);

            auto flushInv = [&](bool write) {
                if (coherent) return;
                vk::MappedMemoryRange r{};
                r.setMemory(dm.get()).setOffset(0).setSize(bytes);
                if (write)
                    vm.device->flushMappedMemoryRanges(r);
                else
                    vm.device->invalidateMappedMemoryRanges(r);
            };

            const int reps = 5;
            // ---- host write ----
            double wBest = 1e30;
            for (int rep = 0; rep < reps; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                memcpy(p, src.data(), bytes);
                flushInv(true);
                wBest = std::min(
                    wBest, std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count());
            }
            // ---- host read ----
            double rBest = 1e30;
            for (int rep = 0; rep < reps; ++rep) {
                flushInv(false);
                auto t0 = std::chrono::steady_clock::now();
                memcpy(dst.data(), p, bytes);
                rBest = std::min(
                    rBest, std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - t0)
                               .count());
            }
            vm.device->unmapMemory(dm.get());

            double wgbs = bytes / wBest / 1e9;
            double rgbs = bytes / rBest / 1e9;
            printf("%-6u %-32s %12.2f %12.2f\n", t,
                   flagString(fl).c_str(), wgbs, rgbs);
            bool devlocal =
                bool(fl & vk::MemoryPropertyFlagBits::eDeviceLocal);
            if (cached)
                bestCachedRead = std::max(bestCachedRead, rgbs);
            if (!cached && !devlocal)
                wcRead = std::max(wcRead, rgbs); // write-combined types
        }

        if (bestCachedRead > 0 && wcRead > 0) {
            printf("\nHOST_CACHED vs write-combined read speedup: %.1fx\n",
                   bestCachedRead / wcRead);
            printf("CONCLUSION: %.1fx\n", bestCachedRead / wcRead);
        } else {
            printf("\n(no cached/write-combined pair to compare)\n");
            printf("CONCLUSION: n/a\n");
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
