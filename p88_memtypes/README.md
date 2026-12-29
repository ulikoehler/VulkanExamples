# p88_memtypes — Vulkan memory types decoded and benchmarked

Enumerates every memory type of the device and measures host memcpy
write/read bandwidth for each HOST_VISIBLE one — demonstrating why
`HOST_CACHED` is the difference between a fast and an unusable
readback path. Motivated by
[s8stab](https://github.com/ulikoehler/Super8Stabilizer), where memory
type selection alone doubled end-to-end throughput (38 → 78 fps).

**Tutorial post:** [Vulkan memory types explained and benchmarked — why HOST_CACHED matters](https://techoverflow.net/2026/12/29/vulkan-memory-types-explained-and-benchmarked-why-host-cached-matters/)
on [TechOverflow](https://techoverflow.net).

## The trap

`memoryType(bits, HOST_VISIBLE | HOST_COHERENT)` written naively
returns the FIRST matching type — on many drivers that is a
**write-combined** type: writes are aggregated in WC buffers (full
speed), but reads bypass the CPU cache entirely. Measured on a RADV
Renoir APU:

```
type   flags                              write GB/s    read GB/s
2      HOST_VIS|COHERENT                       11.65         0.15   <- WC!
5      HOST_VIS|COHERENT|CACHED                 9.56         3.55
3      DEV_LOCAL|HOST_VIS|COHERENT             13.14         4.22
```

Write bandwidth is fine everywhere (~11 GB/s); **read** bandwidth on
the write-combined types collapses to 0.15 GB/s — a **24x** penalty.
On unified-memory systems the DEV_LOCAL host-visible types are
cacheable system memory in practice and read fast even without the
CACHED bit; the first HOST_VISIBLE match typically isn't one of them.

## Build / run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
./app                # enumerate + benchmark all host-visible types
./app --size 128     # benchmark with 128 MiB buffers
./check.py           # structural verification of the output
```

Non-coherent types (if the device exposes any) are benchmarked with
proper `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`.
