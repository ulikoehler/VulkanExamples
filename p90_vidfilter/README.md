# p90_vidfilter — Vulkan compute as a streaming ffmpeg filter

Reads NV12 rawvideo frames from stdin, processes each on the GPU, and
writes NV12 frames to stdout — a drop-in pipe filter for ffmpeg
transcoding pipelines. The streaming architecture of
[s8stab](https://github.com/ulikoehler/Super8Stabilizer) as a minimal
reusable pattern.

**Tutorial post:** [Vulkan compute as an ffmpeg pipe filter — streaming video through compute shaders](https://techoverflow.net/2026/12/29/vulkan-compute-as-an-ffmpeg-pipe-filter-streaming-video-through-compute-shaders/)
on [TechOverflow](https://techoverflow.net).

```
ffmpeg -i in.mp4 -f rawvideo -pix_fmt nv12 - \
    | ./app 640 480 1.5 -0.5 \
    | ffmpeg -y -f rawvideo -pix_fmt nv12 -s 640x480 -r 25 -i - out.mp4
```

With hardware acceleration on both ends (VAAPI):

```
ffmpeg -hwaccel vaapi -hwaccel_output_format vaapi -i in.mp4 \
       -vf hwdownload,format=nv12 -f rawvideo -pix_fmt nv12 - \
    | ./app 1440 1080 1.5 -0.5 \
    | ffmpeg -y -vaapi_device /dev/dri/renderD128 \
       -f rawvideo -pix_fmt nv12 -s 1440x1080 -r 20 -i - \
       -vf hwupload -c:v h264_vaapi -qp 18 out.mp4
```

## Techniques on display

- **Reader/writer thread architecture**: the reader thread blocks on
  stdin, the writer thread blocks on stdout backpressure — never the
  GPU loop. A bounded pool of recycled frame buffers is the only
  backpressure mechanism; nothing allocates in the steady state.
- **HOST_CACHED-preferred memory type selection** (see `p88_memtypes`):
  the output frame buffer is CPU-read every frame — the naive first
  HOST_VISIBLE type is write-combined and reads an order of magnitude
  slower.
- **Persistent GPU-side state across frames**: a small state buffer
  survives all submissions; a single-invocation kernel advances a
  frame counter that the shift kernel burns into the video corner as
  binary bars — GPU-resident state that never round-trips the host.
  (Watch the top-left corner of the output video blink in binary.)
- **stdout hygiene for pipe filters**: stdout is the video stream.
  A single stray `printf` (e.g. a device-selection banner) corrupts
  the output — the app `dup`s the real stdout for frames and sends
  fd 1 to `/dev/null`.

The frame operation itself is the NV12 sub-pixel bilinear shift of
`p86_nv12proc` — replace it with your own kernel; the plumbing is the
point.

## Build / verify

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc -lpthread
./check.py    # streams a synthetic ffmpeg testsrc2 video through the
              # pipe and verifies sizes, counter state and pixels
```

Measured on a Renoir APU: ~1500 fps at 320×240 (testsrc2) — the filter
is never the bottleneck next to the codecs.
