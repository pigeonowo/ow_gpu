# `ow_gpu` — Cross-Platform WebGPU Library for Onyx

`ow_gpu` is a WebGPU library for the [Onyx](https://onyxlang.io) programming language (tested with Onyx 2611) that lets you write **one** Onyx codebase targeting both:

- **Native (`-r onyx`)** via [`wgpu-native`](https://github.com/gfx-rs/wgpu-native) (`webgpu.h` / `wgpu.h`)
- **Web (`-r js`)** via the browser's native WebGPU API (`navigator.gpu`)

---

## Architecture & Linking Decisions

### 1. Native Backend: `wgpu-native` (Statically Linked into `onyx_ow_gpu.so`)
- **Why `wgpu-native`?** It provides prebuilt C-ABI releases (`webgpu.h`, `wgpu.h`, `libwgpu_native.a`, `libwgpu_native.so`) for Linux, macOS, and Windows without requiring a multi-hour Dawn/Chromium source build.
- **Default linking strategy — Static (`libwgpu_native.a` -> `onyx_ow_gpu.so`):**
  - `build.onyx` statically links `libwgpu_native.a` into a **single, self-contained** `onyx_ow_gpu.so` (or `.dylib` on macOS) with `-Wl,--gc-sections`.
  - On Linux, `ldd onyx_ow_gpu.so` depends **only** on `libc`, `libm`, and `libgcc_s` (`wgpu-native` dynamically opens Vulkan/OpenGL drivers at runtime).
  - This eliminates `LD_LIBRARY_PATH` / `RPATH` issues when `onyx-pkg` moves `onyx_ow_gpu.so` into `./bin/` or when installing into `~/.onyx/lib/`.
- **Optional dynamic linking:** Set `OW_GPU_DYNAMIC=1` when running `onyx run build.onyx` to dynamically link against `libwgpu_native.so` (with `-Wl,-rpath`) for faster iterative rebuilds during C bridge development.
- **Custom `wgpu-native` location:** Set `WGPU_NATIVE_DIR=/path/to/wgpu-native` to skip the automatic download into `vendor/wgpu-native/`.

### 2. Unified `#foreign "onyx_ow_gpu"` ABI (Native & Web)
- On **Native** (`runtime.runtime == .Onyx`), `src/ffi.onyx` binds `#foreign "onyx_ow_gpu"` to `#library "onyx_ow_gpu"`.
- On **Web** (`runtime.runtime == .Js`), `module.onyx` embeds `#js #order -10 #file "./js/ow_gpu.js"`, which calls `Onyx.register_module("onyx_ow_gpu", ...)` and implements the exact same `#foreign "onyx_ow_gpu"` functions against `navigator.gpu`.
- **Opaque `u32` Handle Tables:** All GPU objects (`Instance`, `Adapter`, `Device`, `Queue`, `Surface`, `Buffer`, `Texture`, `TextureView`, `Sampler`, `ShaderModule`, `BindGroupLayout`, `BindGroup`, `PipelineLayout`, `RenderPipeline`, `ComputePipeline`, `CommandEncoder`, `RenderPassEncoder`, `ComputePassEncoder`, `CommandBuffer`) are `#distinct u32` handle IDs (`0` = invalid/null). This avoids 32-bit WASM vs. 64-bit native pointer mismatches and maps cleanly to JS object tables.
- **Pointer-Free POD FFI Structs:** Complex descriptors (bind groups, vertex layouts, render pipelines, render passes) are marshaled through flat, naturally aligned structs containing only scalar `u32`/`u64`/`f32`/`f64` fields, read identically via `ONYX_PTR(...)` in C and `DataView` in JS.
- **Portable Async Callbacks:** `request_adapter`, `request_device`, `buffer_map_async`, and `request_animation_frame` register callbacks in an Onyx slot table and receive completions via a single `#export "__ow_gpu_dispatch_callback"` trampoline. On native, callbacks are queued and flushed after `wgpu-native` calls return to prevent reentrancy hazards.

---

## Building & Installing

### Build the native library
`build.onyx` automatically downloads `wgpu-native v29.0.1.1` into `vendor/wgpu-native/` (if not already present) and builds `onyx_ow_gpu.so` (Linux), `onyx_ow_gpu.dylib` (macOS), or `onyx_ow_gpu.dll` (Windows):

```bash
# Linux / macOS
~/.onyx/bin/onyx run build.onyx

# Windows (from a Visual Studio Developer Command Prompt, or with CC=clang)
onyx run build.onyx
```

### Optional: Install globally into `~/.onyx/lib/`
```bash
~/.onyx/bin/onyx run build.onyx -- --install
```

### Using as an `onyx-pkg` dependency
`onyx-pkg.kdl` declares:
```kdl
native {
    library "onyx_ow_gpu"
    build "onyx run build.onyx"
}
```
When added to another Onyx project and synced with `onyx pkg sync`, `onyx-pkg` automatically runs `onyx run build.onyx` and places `onyx_ow_gpu.so` into `./bin/`.

---

## Running the Examples

### 1. Compute Shader (`examples/compute_add.onyx`)
Runs a WGSL compute shader (`data[i] = data[i] * 2.0 + 1.0`) on the GPU and reads back the buffer.

- **Native:**
  ```bash
  ~/.onyx/bin/onyx run examples/compute_add.onyx
  ```
- **Web:**
  ```bash
  ~/.onyx/bin/onyx build -r js -o examples/web/compute_add.wasm examples/compute_add.onyx
  ```

### 2. Triangle Renderer (`examples/render_triangle.onyx`)
Renders an RGB triangle — to an offscreen 256×256 `out.ppm` image on native, or live onto `<canvas id="gpu-canvas">` on the web.

- **Native:**
  ```bash
  ~/.onyx/bin/onyx run examples/render_triangle.onyx
  ```
- **Web:**
  ```bash
  ~/.onyx/bin/onyx build -r js -o examples/web/render_triangle.wasm examples/render_triangle.onyx
  python3 -m http.server 8000 -d examples/web
  # Open http://localhost:8000 in a WebGPU-enabled browser (Chrome/Edge/Firefox Nightly)
  ```

### 3. Native GLFW Window (`examples/glfw_triangle/`)
Uses the official Onyx [`glfw3`](https://github.com/onyx-lang/pkg-glfw3) package and `ow_gpu.create_surface_from_glfw_window(...)` (which resolves GLFW native X11/Wayland handles dynamically via `dlopen`/`dlsym`, keeping `onyx_ow_gpu.so` free of link-time GLFW dependencies):

```bash
cd examples/glfw_triangle
~/.onyx/bin/onyx sync
~/.onyx/bin/onyx run main.onyx
```

---

## Project Layout

```
ow_gpu/
├── onyx-pkg.kdl               # Onyx package manifest with native build hook
├── module.onyx                # Package root (loads src/* and embeds js/ow_gpu.js on web)
├── build.onyx                 # Native build script (fetches wgpu-native & links onyx_ow_gpu.so)
├── src/
│   ├── types.onyx             # Handles, enums, #flags bitmasks, descriptors, POD FFI structs
│   ├── ffi.onyx               # Unified #foreign "onyx_ow_gpu" ABI
│   └── api.onyx               # Idiomatic Onyx wrappers & callback dispatcher
├── native/
│   └── ow_gpu.c               # C bridge: onyx_library.h <-> wgpu-native (webgpu.h/wgpu.h)
├── js/
│   └── ow_gpu.js              # Browser WebGPU backend: Onyx.register_module("onyx_ow_gpu", ...)
└── examples/
    ├── compute_add.onyx       # Portable compute shader example (native + web)
    ├── render_triangle.onyx   # Portable render pipeline example (native offscreen + web canvas)
    └── web/index.html         # Browser test harness
```
