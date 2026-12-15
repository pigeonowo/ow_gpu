#define ONYX_LIBRARY_NAME onyx_ow_gpu
#include "onyx_library.h"

#include "webgpu/webgpu.h"
#include "webgpu/wgpu.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// ============================================================================
// Generic u32 Handle Table (0 = invalid / null)
// ============================================================================

typedef struct {
    void **items;
    uint32_t capacity;
    uint32_t count;
} HandleTable;

static uint32_t table_insert(HandleTable *t, void *ptr) {
    if (!ptr) return 0;
    for (uint32_t i = 0; i < t->count; i++) {
        if (t->items[i] == NULL) {
            t->items[i] = ptr;
            return i + 1;
        }
    }
    if (t->count >= t->capacity) {
        uint32_t new_cap = t->capacity ? t->capacity * 2 : 64;
        void **new_items = (void **)realloc(t->items, new_cap * sizeof(void *));
        if (!new_items) return 0;
        t->items = new_items;
        t->capacity = new_cap;
    }
    t->items[t->count] = ptr;
    t->count++;
    return t->count;
}

static void *table_get(HandleTable *t, uint32_t handle) {
    if (handle == 0 || handle > t->count) return NULL;
    return t->items[handle - 1];
}

static void *table_take(HandleTable *t, uint32_t handle) {
    if (handle == 0 || handle > t->count) return NULL;
    void *ptr = t->items[handle - 1];
    t->items[handle - 1] = NULL;
    return ptr;
}

static HandleTable g_instances;
static HandleTable g_adapters;
static HandleTable g_devices;
static HandleTable g_queues;
static HandleTable g_surfaces;
static HandleTable g_shaders;
static HandleTable g_buffers;
static HandleTable g_textures;
static HandleTable g_texture_views;
static HandleTable g_samplers;
static HandleTable g_bind_group_layouts;
static HandleTable g_bind_groups;
static HandleTable g_pipeline_layouts;
static HandleTable g_compute_pipelines;
static HandleTable g_render_pipelines;
static HandleTable g_command_encoders;
static HandleTable g_compute_passes;
static HandleTable g_render_passes;
static HandleTable g_command_buffers;

// ============================================================================
// Reentrancy-Safe Callback Queue -> Onyx __ow_gpu_dispatch_callback
// ============================================================================

typedef struct {
    uint32_t cb_id;
    uint32_t status;
    uint32_t value;
} PendingCallback;

static PendingCallback g_pending_cbs[256];
static uint32_t g_pending_cb_count = 0;

static void queue_callback(uint32_t cb_id, uint32_t status, uint32_t value) {
    if (g_pending_cb_count < 256) {
        g_pending_cbs[g_pending_cb_count++] = (PendingCallback){ cb_id, status, value };
    }
}

static void dispatch_single_callback(uint32_t cb_id, uint32_t status, uint32_t value) {
    if (!runtime) return;
    wasm_extern_t *ext = runtime->wasm_extern_lookup_by_name(
        runtime->wasm_module, runtime->wasm_instance, "__ow_gpu_dispatch_callback"
    );
    if (!ext) return;
    wasm_func_t *fn = runtime->wasm_extern_as_func(ext);
    if (!fn) return;

    wasm_val_t args[3] = {
        WASM_I32_VAL((int32_t)cb_id),
        WASM_I32_VAL((int32_t)status),
        WASM_I32_VAL((int32_t)value),
    };
    wasm_val_vec_t args_vec = WASM_ARRAY_VEC(args);
    wasm_val_vec_t res_vec = WASM_EMPTY_VEC;
    wasm_trap_t *trap = runtime->wasm_func_call(fn, &args_vec, &res_vec);
    if (trap) {
        runtime->onyx_print_trap(trap);
    }
}

static void flush_callbacks(void) {
    while (g_pending_cb_count > 0) {
        PendingCallback local[256];
        uint32_t n = g_pending_cb_count;
        memcpy(local, g_pending_cbs, n * sizeof(PendingCallback));
        g_pending_cb_count = 0;
        for (uint32_t i = 0; i < n; i++) {
            dispatch_single_callback(local[i].cb_id, local[i].status, local[i].value);
        }
    }
}

// ============================================================================
// Helper: WGPUStringView from Onyx str (ptr, len)
// ============================================================================

static WGPUStringView make_string_view(int32_t ptr, int32_t len) {
    if (ptr == 0 || len <= 0) {
        return (WGPUStringView){ NULL, 0 };
    }
    return (WGPUStringView){ (const char *)ONYX_PTR(ptr), (size_t)len };
}

// ============================================================================
// Enum Conversions (ow_gpu numeric IDs -> webgpu.h enums)
// ============================================================================

static WGPUTextureFormat map_texture_format(uint32_t f) {
    switch (f) {
        case 1:  return WGPUTextureFormat_R8Unorm;
        case 2:  return WGPUTextureFormat_RG8Unorm;
        case 3:  return WGPUTextureFormat_RGBA8Unorm;
        case 4:  return WGPUTextureFormat_RGBA8UnormSrgb;
        case 5:  return WGPUTextureFormat_BGRA8Unorm;
        case 6:  return WGPUTextureFormat_BGRA8UnormSrgb;
        case 7:  return WGPUTextureFormat_R16Float;
        case 8:  return WGPUTextureFormat_RG16Float;
        case 9:  return WGPUTextureFormat_RGBA16Float;
        case 10: return WGPUTextureFormat_R32Float;
        case 11: return WGPUTextureFormat_RG32Float;
        case 12: return WGPUTextureFormat_RGBA32Float;
        case 13: return WGPUTextureFormat_R32Uint;
        case 14: return WGPUTextureFormat_RGBA32Uint;
        case 15: return WGPUTextureFormat_Depth16Unorm;
        case 16: return WGPUTextureFormat_Depth24Plus;
        case 17: return WGPUTextureFormat_Depth24PlusStencil8;
        case 18: return WGPUTextureFormat_Depth32Float;
        default: return WGPUTextureFormat_Undefined;
    }
}

static uint32_t unmap_texture_format(WGPUTextureFormat f) {
    switch (f) {
        case WGPUTextureFormat_R8Unorm:             return 1;
        case WGPUTextureFormat_RG8Unorm:            return 2;
        case WGPUTextureFormat_RGBA8Unorm:          return 3;
        case WGPUTextureFormat_RGBA8UnormSrgb:      return 4;
        case WGPUTextureFormat_BGRA8Unorm:          return 5;
        case WGPUTextureFormat_BGRA8UnormSrgb:      return 6;
        case WGPUTextureFormat_R16Float:            return 7;
        case WGPUTextureFormat_RG16Float:           return 8;
        case WGPUTextureFormat_RGBA16Float:         return 9;
        case WGPUTextureFormat_R32Float:            return 10;
        case WGPUTextureFormat_RG32Float:           return 11;
        case WGPUTextureFormat_RGBA32Float:         return 12;
        case WGPUTextureFormat_R32Uint:             return 13;
        case WGPUTextureFormat_RGBA32Uint:          return 14;
        case WGPUTextureFormat_Depth16Unorm:        return 15;
        case WGPUTextureFormat_Depth24Plus:         return 16;
        case WGPUTextureFormat_Depth24PlusStencil8: return 17;
        case WGPUTextureFormat_Depth32Float:        return 18;
        default: return 0;
    }
}

static WGPUTextureDimension map_texture_dim(uint32_t d) {
    switch (d) {
        case 1:  return WGPUTextureDimension_1D;
        case 3:  return WGPUTextureDimension_3D;
        default: return WGPUTextureDimension_2D;
    }
}

static WGPUTextureViewDimension map_texture_view_dim(uint32_t d) {
    switch (d) {
        case 1:  return WGPUTextureViewDimension_1D;
        case 2:  return WGPUTextureViewDimension_2D;
        case 3:  return WGPUTextureViewDimension_2DArray;
        case 4:  return WGPUTextureViewDimension_Cube;
        case 5:  return WGPUTextureViewDimension_CubeArray;
        case 6:  return WGPUTextureViewDimension_3D;
        default: return WGPUTextureViewDimension_Undefined;
    }
}

static WGPUAddressMode map_address_mode(uint32_t m) {
    switch (m) {
        case 1:  return WGPUAddressMode_Repeat;
        case 2:  return WGPUAddressMode_MirrorRepeat;
        default: return WGPUAddressMode_ClampToEdge;
    }
}

static WGPUFilterMode map_filter_mode(uint32_t m) {
    return m == 1 ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
}

static WGPUMipmapFilterMode map_mipmap_filter_mode(uint32_t m) {
    return m == 1 ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
}

static WGPUCompareFunction map_compare_func(uint32_t c) {
    switch (c) {
        case 1:  return WGPUCompareFunction_Never;
        case 2:  return WGPUCompareFunction_Less;
        case 3:  return WGPUCompareFunction_Equal;
        case 4:  return WGPUCompareFunction_LessEqual;
        case 5:  return WGPUCompareFunction_Greater;
        case 6:  return WGPUCompareFunction_NotEqual;
        case 7:  return WGPUCompareFunction_GreaterEqual;
        case 8:  return WGPUCompareFunction_Always;
        default: return WGPUCompareFunction_Undefined;
    }
}

static WGPUPrimitiveTopology map_topology(uint32_t t) {
    switch (t) {
        case 0:  return WGPUPrimitiveTopology_PointList;
        case 1:  return WGPUPrimitiveTopology_LineList;
        case 2:  return WGPUPrimitiveTopology_LineStrip;
        case 4:  return WGPUPrimitiveTopology_TriangleStrip;
        default: return WGPUPrimitiveTopology_TriangleList;
    }
}

static WGPUFrontFace map_front_face(uint32_t f) {
    return f == 1 ? WGPUFrontFace_CW : WGPUFrontFace_CCW;
}

static WGPUCullMode map_cull_mode(uint32_t c) {
    switch (c) {
        case 1:  return WGPUCullMode_Front;
        case 2:  return WGPUCullMode_Back;
        default: return WGPUCullMode_None;
    }
}

static WGPULoadOp map_load_op(uint32_t op) {
    switch (op) {
        case 1:  return WGPULoadOp_Load;
        case 2:  return WGPULoadOp_Clear;
        default: return WGPULoadOp_Undefined;
    }
}

static WGPUStoreOp map_store_op(uint32_t op) {
    switch (op) {
        case 1:  return WGPUStoreOp_Store;
        case 2:  return WGPUStoreOp_Discard;
        default: return WGPUStoreOp_Undefined;
    }
}

static WGPUIndexFormat map_index_format(uint32_t f) {
    return f == 1 ? WGPUIndexFormat_Uint16 : WGPUIndexFormat_Uint32;
}

static WGPUVertexStepMode map_step_mode(uint32_t m) {
    return m == 1 ? WGPUVertexStepMode_Instance : WGPUVertexStepMode_Vertex;
}

static WGPUVertexFormat map_vertex_format(uint32_t f) {
    switch (f) {
        case 1:  return WGPUVertexFormat_Float32;
        case 2:  return WGPUVertexFormat_Float32x2;
        case 3:  return WGPUVertexFormat_Float32x3;
        case 4:  return WGPUVertexFormat_Float32x4;
        case 5:  return WGPUVertexFormat_Uint32;
        case 6:  return WGPUVertexFormat_Uint32x2;
        case 7:  return WGPUVertexFormat_Uint32x3;
        case 8:  return WGPUVertexFormat_Uint32x4;
        case 9:  return WGPUVertexFormat_Sint32;
        case 10: return WGPUVertexFormat_Sint32x2;
        case 11: return WGPUVertexFormat_Sint32x3;
        case 12: return WGPUVertexFormat_Sint32x4;
        case 13: return WGPUVertexFormat_Unorm8x4;
        default: return WGPUVertexFormat_Float32x3;
    }
}

static WGPUBufferBindingType map_buffer_binding_type(uint32_t t) {
    switch (t) {
        case 1:  return WGPUBufferBindingType_Uniform;
        case 2:  return WGPUBufferBindingType_Storage;
        case 3:  return WGPUBufferBindingType_ReadOnlyStorage;
        default: return WGPUBufferBindingType_Undefined;
    }
}

static WGPUSamplerBindingType map_sampler_binding_type(uint32_t t) {
    switch (t) {
        case 1:  return WGPUSamplerBindingType_Filtering;
        case 2:  return WGPUSamplerBindingType_NonFiltering;
        case 3:  return WGPUSamplerBindingType_Comparison;
        default: return WGPUSamplerBindingType_Undefined;
    }
}

static WGPUTextureSampleType map_texture_sample_type(uint32_t t) {
    switch (t) {
        case 1:  return WGPUTextureSampleType_Float;
        case 2:  return WGPUTextureSampleType_UnfilterableFloat;
        case 3:  return WGPUTextureSampleType_Depth;
        case 4:  return WGPUTextureSampleType_Sint;
        case 5:  return WGPUTextureSampleType_Uint;
        default: return WGPUTextureSampleType_Undefined;
    }
}

static WGPUBlendFactor map_blend_factor(uint32_t f) {
    switch (f) {
        case 0: return WGPUBlendFactor_Zero;
        case 1: return WGPUBlendFactor_One;
        case 2: return WGPUBlendFactor_Src;
        case 3: return WGPUBlendFactor_OneMinusSrc;
        case 4: return WGPUBlendFactor_SrcAlpha;
        case 5: return WGPUBlendFactor_OneMinusSrcAlpha;
        case 6: return WGPUBlendFactor_Dst;
        case 7: return WGPUBlendFactor_OneMinusDst;
        case 8: return WGPUBlendFactor_DstAlpha;
        case 9: return WGPUBlendFactor_OneMinusDstAlpha;
        default: return WGPUBlendFactor_One;
    }
}

static WGPUBlendOperation map_blend_op(uint32_t op) {
    switch (op) {
        case 1:  return WGPUBlendOperation_Subtract;
        case 2:  return WGPUBlendOperation_ReverseSubtract;
        case 3:  return WGPUBlendOperation_Min;
        case 4:  return WGPUBlendOperation_Max;
        default: return WGPUBlendOperation_Add;
    }
}

static WGPUPresentMode map_present_mode(uint32_t m) {
    switch (m) {
        case 1:  return WGPUPresentMode_FifoRelaxed;
        case 2:  return WGPUPresentMode_Immediate;
        case 3:  return WGPUPresentMode_Mailbox;
        default: return WGPUPresentMode_Fifo;
    }
}

static WGPUCompositeAlphaMode map_alpha_mode(uint32_t m) {
    switch (m) {
        case 1:  return WGPUCompositeAlphaMode_Opaque;
        case 2:  return WGPUCompositeAlphaMode_Premultiplied;
        default: return WGPUCompositeAlphaMode_Auto;
    }
}

static WGPUPowerPreference map_power_pref(uint32_t p) {
    switch (p) {
        case 1:  return WGPUPowerPreference_LowPower;
        case 2:  return WGPUPowerPreference_HighPerformance;
        default: return WGPUPowerPreference_Undefined;
    }
}

// ============================================================================
// Flat POD FFI Structs (must match src/types.onyx exactly!)
// ============================================================================

typedef struct {
    uint32_t binding;
    uint32_t visibility;
    uint32_t kind;
    uint32_t buffer_type;
    uint32_t buffer_has_dynamic_offset;
    uint32_t sampler_type;
    uint64_t buffer_min_binding_size;
    uint32_t texture_sample_type;
    uint32_t texture_view_dimension;
    uint32_t texture_multisampled;
    uint32_t _pad;
} RawBindGroupLayoutEntry;

typedef struct {
    uint32_t binding;
    uint32_t kind;
    uint32_t handle;
    uint32_t _pad;
    uint64_t offset;
    uint64_t size;
} RawBindGroupEntry;

typedef struct {
    uint32_t format;
    uint32_t shader_location;
    uint64_t offset;
} RawVertexAttribute;

typedef struct {
    uint64_t array_stride;
    uint32_t step_mode;
    uint32_t attr_start;
    uint32_t attr_count;
    uint32_t _pad;
} RawVertexBufferLayout;

typedef struct {
    uint32_t format;
    uint32_t write_mask;
    uint32_t blend_enabled;
    uint32_t color_op;
    uint32_t color_src;
    uint32_t color_dst;
    uint32_t alpha_op;
    uint32_t alpha_src;
    uint32_t alpha_dst;
    uint32_t _pad;
} RawColorTarget;

typedef struct {
    uint32_t view;
    uint32_t resolve_target;
    uint32_t load_op;
    uint32_t store_op;
    double clear_r;
    double clear_g;
    double clear_b;
    double clear_a;
} RawRenderPassColorAttachment;

typedef struct {
    uint32_t enabled;
    uint32_t view;
    uint32_t depth_load_op;
    uint32_t depth_store_op;
    float depth_clear_value;
    uint32_t depth_read_only;
} RawRenderPassDepthStencil;

typedef struct {
    uint32_t layout;
    uint32_t vertex_module;
    uint32_t fragment_module;
    uint32_t topology;
    uint32_t front_face;
    uint32_t cull_mode;
    uint32_t sample_count;
    uint32_t depth_enabled;
    uint32_t depth_format;
    uint32_t depth_write_enabled;
    uint32_t depth_compare;
    uint32_t _pad;
} RawRenderPipelineDesc;

// ============================================================================
// Instance & Events
// ============================================================================

ONYX_DEF(__create_instance, (), (INT)) {
    WGPUInstanceDescriptor desc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    WGPUInstance inst = wgpuCreateInstance(&desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_instances, inst));
    return NULL;
}

ONYX_DEF(__release_instance, (INT), ()) {
    WGPUInstance inst = (WGPUInstance)table_take(&g_instances, (uint32_t)params->data[0].of.i32);
    if (inst) wgpuInstanceRelease(inst);
    return NULL;
}

ONYX_DEF(__instance_process_events, (INT), ()) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    if (inst) {
        wgpuInstanceProcessEvents(inst);
        flush_callbacks();
    }
    return NULL;
}

// ============================================================================
// Surfaces
// ============================================================================

ONYX_DEF(__create_surface_from_canvas, (INT, PTR, INT), (INT)) {
    // Canvas surfaces are Web-only; return 0 on native.
    (void)params;
    results->data[0] = WASM_I32_VAL(0);
    return NULL;
}

ONYX_DEF(__create_surface_from_xlib, (INT, LONG, LONG), (INT)) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    if (!inst) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSurfaceSourceXlibWindow xlib = WGPU_SURFACE_SOURCE_XLIB_WINDOW_INIT;
    xlib.display = (void *)(uintptr_t)params->data[1].of.i64;
    xlib.window  = (uint64_t)params->data[2].of.i64;

    WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
    desc.nextInChain = &xlib.chain;

    WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
    return NULL;
}

ONYX_DEF(__create_surface_from_wayland, (INT, LONG, LONG), (INT)) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    if (!inst) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSurfaceSourceWaylandSurface wl = WGPU_SURFACE_SOURCE_WAYLAND_SURFACE_INIT;
    wl.display = (void *)(uintptr_t)params->data[1].of.i64;
    wl.surface = (void *)(uintptr_t)params->data[2].of.i64;

    WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
    desc.nextInChain = &wl.chain;

    WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
    return NULL;
}

ONYX_DEF(__create_surface_from_metal_layer, (INT, LONG), (INT)) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    if (!inst) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSurfaceSourceMetalLayer metal = WGPU_SURFACE_SOURCE_METAL_LAYER_INIT;
    metal.layer = (void *)(uintptr_t)params->data[1].of.i64;

    WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
    desc.nextInChain = &metal.chain;

    WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
    return NULL;
}

ONYX_DEF(__create_surface_from_windows_hwnd, (INT, LONG, LONG), (INT)) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    if (!inst) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSurfaceSourceWindowsHWND hwnd = WGPU_SURFACE_SOURCE_WINDOWS_HWND_INIT;
    hwnd.hinstance = (void *)(uintptr_t)params->data[1].of.i64;
    hwnd.hwnd      = (void *)(uintptr_t)params->data[2].of.i64;

    WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
    desc.nextInChain = &hwnd.chain;

    WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
    return NULL;
}

ONYX_DEF(__create_surface_from_glfw_window, (INT, LONG), (INT)) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    void *glfw_win    = (void *)(uintptr_t)params->data[1].of.i64;
    if (!inst || !glfw_win) { results->data[0] = WASM_I32_VAL(0); return NULL; }

#if defined(__linux__)
    void *lib = dlopen("libglfw.so.3", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libglfw.so", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libglfw.so.3", RTLD_LAZY);
    if (!lib) lib = dlopen("libglfw.so", RTLD_LAZY);
    if (!lib) lib = RTLD_DEFAULT;

    typedef int (*fn_get_platform)(void);
    typedef void *(*fn_get_wl_display)(void);
    typedef void *(*fn_get_wl_window)(void *);
    typedef void *(*fn_get_x11_display)(void);
    typedef unsigned long (*fn_get_x11_window)(void *);

    fn_get_platform get_platform = (fn_get_platform)dlsym(lib, "glfwGetPlatform");
    int platform = get_platform ? get_platform() : 0;

    // GLFW_PLATFORM_WAYLAND = 0x00060003, GLFW_PLATFORM_X11 = 0x00060004
    if (platform == 0x00060003 || platform == 0) {
        fn_get_wl_display get_wl_dpy = (fn_get_wl_display)dlsym(lib, "glfwGetWaylandDisplay");
        fn_get_wl_window  get_wl_win = (fn_get_wl_window)dlsym(lib, "glfwGetWaylandWindow");
        if (get_wl_dpy && get_wl_win) {
            void *dpy  = get_wl_dpy();
            void *surf = get_wl_win(glfw_win);
            if (dpy && surf) {
                WGPUSurfaceSourceWaylandSurface wl = WGPU_SURFACE_SOURCE_WAYLAND_SURFACE_INIT;
                wl.display = dpy;
                wl.surface = surf;
                WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
                desc.nextInChain = &wl.chain;
                WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
                results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
                return NULL;
            }
        }
    }

    if (platform == 0x00060004 || platform == 0) {
        fn_get_x11_display get_x11_dpy = (fn_get_x11_display)dlsym(lib, "glfwGetX11Display");
        fn_get_x11_window  get_x11_win = (fn_get_x11_window)dlsym(lib, "glfwGetX11Window");
        if (get_x11_dpy && get_x11_win) {
            void *dpy = get_x11_dpy();
            unsigned long win = get_x11_win(glfw_win);
            if (dpy && win) {
                WGPUSurfaceSourceXlibWindow xlib = WGPU_SURFACE_SOURCE_XLIB_WINDOW_INIT;
                xlib.display = dpy;
                xlib.window  = (uint64_t)win;
                WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
                desc.nextInChain = &xlib.chain;
                WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
                results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
                return NULL;
            }
        }
    }
#elif defined(_WIN32)
    typedef HWND (*fn_get_win32_window)(void *);
    fn_get_win32_window get_win32_win = NULL;

    const char *candidates[] = { "glfw3.dll", "onyx_glfw3.dll", NULL };
    for (int i = 0; i < 3 && !get_win32_win; i++) {
        HMODULE mod = GetModuleHandleA(candidates[i]);
        if (mod) {
            get_win32_win = (fn_get_win32_window)GetProcAddress(mod, "glfwGetWin32Window");
        }
    }
    if (!get_win32_win) {
        HMODULE mod = LoadLibraryA("glfw3.dll");
        if (mod) {
            get_win32_win = (fn_get_win32_window)GetProcAddress(mod, "glfwGetWin32Window");
        }
    }

    if (get_win32_win) {
        HWND hwnd = get_win32_win(glfw_win);
        if (hwnd) {
            WGPUSurfaceSourceWindowsHWND win32 = WGPU_SURFACE_SOURCE_WINDOWS_HWND_INIT;
            win32.hinstance = GetModuleHandleA(NULL);
            win32.hwnd      = hwnd;
            WGPUSurfaceDescriptor desc = WGPU_SURFACE_DESCRIPTOR_INIT;
            desc.nextInChain = &win32.chain;
            WGPUSurface surface = wgpuInstanceCreateSurface(inst, &desc);
            results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_surfaces, surface));
            return NULL;
        }
    }
#endif
    fprintf(stderr, "[ow_gpu] Failed to resolve native GLFW surface handles.\n");
    results->data[0] = WASM_I32_VAL(0);
    return NULL;
}

ONYX_DEF(__surface_configure, (INT, INT, INT, INT, INT, INT, INT, INT), ()) {
    WGPUSurface surface = (WGPUSurface)table_get(&g_surfaces, (uint32_t)params->data[0].of.i32);
    WGPUDevice device   = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[1].of.i32);
    if (!surface || !device) return NULL;

    WGPUSurfaceConfiguration cfg = WGPU_SURFACE_CONFIGURATION_INIT;
    cfg.device      = device;
    cfg.format      = map_texture_format((uint32_t)params->data[2].of.i32);
    cfg.usage       = (WGPUTextureUsage)(uint32_t)params->data[3].of.i32;
    cfg.width       = (uint32_t)params->data[4].of.i32;
    cfg.height      = (uint32_t)params->data[5].of.i32;
    cfg.presentMode = map_present_mode((uint32_t)params->data[6].of.i32);
    cfg.alphaMode   = map_alpha_mode((uint32_t)params->data[7].of.i32);
    wgpuSurfaceConfigure(surface, &cfg);
    return NULL;
}

ONYX_DEF(__surface_get_preferred_format, (INT, INT), (INT)) {
    WGPUSurface surface = (WGPUSurface)table_get(&g_surfaces, (uint32_t)params->data[0].of.i32);
    WGPUAdapter adapter = (WGPUAdapter)table_get(&g_adapters, (uint32_t)params->data[1].of.i32);
    if (!surface || !adapter) { results->data[0] = WASM_I32_VAL(5); return NULL; } // BGRA8Unorm fallback

    WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
    if (wgpuSurfaceGetCapabilities(surface, adapter, &caps) == WGPUStatus_Success && caps.formatCount > 0) {
        uint32_t fmt = unmap_texture_format(caps.formats[0]);
        wgpuSurfaceCapabilitiesFreeMembers(caps);
        results->data[0] = WASM_I32_VAL((int32_t)(fmt ? fmt : 5));
        return NULL;
    }
    results->data[0] = WASM_I32_VAL(5);
    return NULL;
}

ONYX_DEF(__surface_get_current_texture, (INT), (INT)) {
    WGPUSurface surface = (WGPUSurface)table_get(&g_surfaces, (uint32_t)params->data[0].of.i32);
    if (!surface) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(surface, &st);
    if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
        st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
        results->data[0] = WASM_I32_VAL(0);
        return NULL;
    }
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_textures, st.texture));
    return NULL;
}

ONYX_DEF(__surface_present, (INT), ()) {
    WGPUSurface surface = (WGPUSurface)table_get(&g_surfaces, (uint32_t)params->data[0].of.i32);
    if (surface) wgpuSurfacePresent(surface);
    return NULL;
}

ONYX_DEF(__release_surface, (INT), ()) {
    WGPUSurface surface = (WGPUSurface)table_take(&g_surfaces, (uint32_t)params->data[0].of.i32);
    if (surface) wgpuSurfaceRelease(surface);
    return NULL;
}

// ============================================================================
// Adapter, Device & Queue
// ============================================================================

static void on_request_adapter_cb(
    WGPURequestAdapterStatus status,
    WGPUAdapter adapter,
    WGPUStringView message,
    void *userdata1,
    void *userdata2
) {
    (void)userdata2;
    uint32_t cb_id = (uint32_t)(uintptr_t)userdata1;
    if (status == WGPURequestAdapterStatus_Success && adapter != NULL) {
        uint32_t handle = table_insert(&g_adapters, adapter);
        queue_callback(cb_id, 0, handle);
    } else {
        if (message.data && message.length > 0) {
            fprintf(stderr, "[ow_gpu] requestAdapter failed: %.*s\n", (int)message.length, message.data);
        }
        queue_callback(cb_id, 1, 0);
    }
}

ONYX_DEF(__request_adapter, (INT, INT, INT, INT, INT), ()) {
    WGPUInstance inst = (WGPUInstance)table_get(&g_instances, (uint32_t)params->data[0].of.i32);
    uint32_t cb_id    = (uint32_t)params->data[4].of.i32;
    if (!inst) {
        dispatch_single_callback(cb_id, 1, 0);
        return NULL;
    }

    WGPURequestAdapterOptions opts = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    opts.compatibleSurface    = (WGPUSurface)table_get(&g_surfaces, (uint32_t)params->data[1].of.i32);
    opts.powerPreference      = map_power_pref((uint32_t)params->data[2].of.i32);
    opts.forceFallbackAdapter = params->data[3].of.i32 != 0;

    WGPURequestAdapterCallbackInfo cb_info = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    cb_info.mode      = WGPUCallbackMode_AllowSpontaneous;
    cb_info.callback  = on_request_adapter_cb;
    cb_info.userdata1 = (void *)(uintptr_t)cb_id;

    wgpuInstanceRequestAdapter(inst, &opts, cb_info);
    flush_callbacks();
    return NULL;
}

ONYX_DEF(__release_adapter, (INT), ()) {
    WGPUAdapter adapter = (WGPUAdapter)table_take(&g_adapters, (uint32_t)params->data[0].of.i32);
    if (adapter) wgpuAdapterRelease(adapter);
    return NULL;
}

static void on_uncaptured_error_cb(
    WGPUDevice const *device,
    WGPUErrorType type,
    WGPUStringView message,
    void *userdata1,
    void *userdata2
) {
    (void)device; (void)userdata1; (void)userdata2;
    fprintf(stderr, "[ow_gpu] uncaptured error (%u): %.*s\n",
        (unsigned)type, (int)message.length, message.data ? message.data : "");
}

static void on_request_device_cb(
    WGPURequestDeviceStatus status,
    WGPUDevice device,
    WGPUStringView message,
    void *userdata1,
    void *userdata2
) {
    (void)userdata2;
    uint32_t cb_id = (uint32_t)(uintptr_t)userdata1;
    if (status == WGPURequestDeviceStatus_Success && device != NULL) {
        uint32_t handle = table_insert(&g_devices, device);
        queue_callback(cb_id, 0, handle);
    } else {
        if (message.data && message.length > 0) {
            fprintf(stderr, "[ow_gpu] requestDevice failed: %.*s\n", (int)message.length, message.data);
        }
        queue_callback(cb_id, 1, 0);
    }
}

ONYX_DEF(__request_device, (INT, PTR, INT, INT), ()) {
    WGPUAdapter adapter = (WGPUAdapter)table_get(&g_adapters, (uint32_t)params->data[0].of.i32);
    uint32_t cb_id      = (uint32_t)params->data[3].of.i32;
    if (!adapter) {
        dispatch_single_callback(cb_id, 1, 0);
        return NULL;
    }

    WGPUDeviceDescriptor desc = WGPU_DEVICE_DESCRIPTOR_INIT;
    desc.label = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.uncapturedErrorCallbackInfo.callback = on_uncaptured_error_cb;

    WGPURequestDeviceCallbackInfo cb_info = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    cb_info.mode      = WGPUCallbackMode_AllowSpontaneous;
    cb_info.callback  = on_request_device_cb;
    cb_info.userdata1 = (void *)(uintptr_t)cb_id;

    wgpuAdapterRequestDevice(adapter, &desc, cb_info);
    flush_callbacks();
    return NULL;
}

ONYX_DEF(__device_get_queue, (INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }
    WGPUQueue queue = wgpuDeviceGetQueue(device);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_queues, queue));
    return NULL;
}

ONYX_DEF(__device_poll, (INT, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }
    WGPUBool done = wgpuDevicePoll(device, params->data[1].of.i32 != 0, NULL);
    flush_callbacks();
    results->data[0] = WASM_I32_VAL(done ? 1 : 0);
    return NULL;
}

ONYX_DEF(__release_device, (INT), ()) {
    WGPUDevice device = (WGPUDevice)table_take(&g_devices, (uint32_t)params->data[0].of.i32);
    if (device) wgpuDeviceRelease(device);
    return NULL;
}

ONYX_DEF(__release_queue, (INT), ()) {
    WGPUQueue queue = (WGPUQueue)table_take(&g_queues, (uint32_t)params->data[0].of.i32);
    if (queue) wgpuQueueRelease(queue);
    return NULL;
}

// ============================================================================
// Shaders
// ============================================================================

ONYX_DEF(__create_shader_module_wgsl, (INT, PTR, INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
    wgsl.code = make_string_view(params->data[3].of.i32, params->data[4].of.i32);

    WGPUShaderModuleDescriptor desc = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    desc.nextInChain = &wgsl.chain;
    desc.label = make_string_view(params->data[1].of.i32, params->data[2].of.i32);

    WGPUShaderModule shader = wgpuDeviceCreateShaderModule(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_shaders, shader));
    return NULL;
}

ONYX_DEF(__release_shader_module, (INT), ()) {
    WGPUShaderModule shader = (WGPUShaderModule)table_take(&g_shaders, (uint32_t)params->data[0].of.i32);
    if (shader) wgpuShaderModuleRelease(shader);
    return NULL;
}

// ============================================================================
// Buffers
// ============================================================================

ONYX_DEF(__create_buffer, (INT, PTR, INT, LONG, INT, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUBufferDescriptor desc = WGPU_BUFFER_DESCRIPTOR_INIT;
    desc.label            = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.size             = (uint64_t)params->data[3].of.i64;
    desc.usage            = (WGPUBufferUsage)(uint32_t)params->data[4].of.i32;
    desc.mappedAtCreation = params->data[5].of.i32 != 0;

    WGPUBuffer buf = wgpuDeviceCreateBuffer(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_buffers, buf));
    return NULL;
}

ONYX_DEF(__buffer_get_size, (INT), (LONG)) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    results->data[0] = WASM_I64_VAL(buf ? (int64_t)wgpuBufferGetSize(buf) : 0);
    return NULL;
}

static void on_buffer_map_cb(
    WGPUMapAsyncStatus status,
    WGPUStringView message,
    void *userdata1,
    void *userdata2
) {
    (void)userdata2;
    uint32_t cb_id = (uint32_t)(uintptr_t)userdata1;
    if (status == WGPUMapAsyncStatus_Success) {
        queue_callback(cb_id, 0, 0);
    } else {
        if (message.data && message.length > 0) {
            fprintf(stderr, "[ow_gpu] bufferMapAsync failed: %.*s\n", (int)message.length, message.data);
        }
        queue_callback(cb_id, 1, 0);
    }
}

ONYX_DEF(__buffer_map_async, (INT, INT, LONG, LONG, INT), ()) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    uint32_t cb_id = (uint32_t)params->data[4].of.i32;
    if (!buf) {
        dispatch_single_callback(cb_id, 1, 0);
        return NULL;
    }

    WGPUMapMode mode = (WGPUMapMode)(uint32_t)params->data[1].of.i32;
    size_t offset    = (size_t)params->data[2].of.i64;
    uint64_t raw_sz  = (uint64_t)params->data[3].of.i64;
    size_t size      = (raw_sz == UINT64_MAX) ? (size_t)wgpuBufferGetSize(buf) - offset : (size_t)raw_sz;

    WGPUBufferMapCallbackInfo cb_info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    cb_info.mode      = WGPUCallbackMode_AllowSpontaneous;
    cb_info.callback  = on_buffer_map_cb;
    cb_info.userdata1 = (void *)(uintptr_t)cb_id;

    wgpuBufferMapAsync(buf, mode, offset, size, cb_info);
    flush_callbacks();
    return NULL;
}

ONYX_DEF(__buffer_read_mapped, (INT, LONG, PTR, INT), (INT)) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    size_t offset  = (size_t)params->data[1].of.i64;
    int32_t dst_p  = params->data[2].of.i32;
    int32_t len    = params->data[3].of.i32;
    if (!buf || dst_p == 0 || len <= 0) {
        results->data[0] = WASM_I32_VAL(0);
        return NULL;
    }
    const void *mapped = wgpuBufferGetConstMappedRange(buf, offset, (size_t)len);
    if (!mapped) {
        results->data[0] = WASM_I32_VAL(0);
        return NULL;
    }
    memcpy(ONYX_PTR(dst_p), mapped, (size_t)len);
    results->data[0] = WASM_I32_VAL(1);
    return NULL;
}

ONYX_DEF(__buffer_write_mapped, (INT, LONG, PTR, INT), (INT)) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    size_t offset  = (size_t)params->data[1].of.i64;
    int32_t src_p  = params->data[2].of.i32;
    int32_t len    = params->data[3].of.i32;
    if (!buf || src_p == 0 || len <= 0) {
        results->data[0] = WASM_I32_VAL(0);
        return NULL;
    }
    void *mapped = wgpuBufferGetMappedRange(buf, offset, (size_t)len);
    if (!mapped) {
        results->data[0] = WASM_I32_VAL(0);
        return NULL;
    }
    memcpy(mapped, ONYX_PTR(src_p), (size_t)len);
    results->data[0] = WASM_I32_VAL(1);
    return NULL;
}

ONYX_DEF(__buffer_unmap, (INT), ()) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    if (buf) wgpuBufferUnmap(buf);
    return NULL;
}

ONYX_DEF(__buffer_destroy, (INT), ()) {
    WGPUBuffer buf = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[0].of.i32);
    if (buf) wgpuBufferDestroy(buf);
    return NULL;
}

ONYX_DEF(__release_buffer, (INT), ()) {
    WGPUBuffer buf = (WGPUBuffer)table_take(&g_buffers, (uint32_t)params->data[0].of.i32);
    if (buf) wgpuBufferRelease(buf);
    return NULL;
}

// ============================================================================
// Textures & Samplers
// ============================================================================

ONYX_DEF(__create_texture, (INT, PTR, INT, INT, INT, INT, INT, INT, INT, INT, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUTextureDescriptor desc = WGPU_TEXTURE_DESCRIPTOR_INIT;
    desc.label                 = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.size.width            = (uint32_t)params->data[3].of.i32;
    desc.size.height           = (uint32_t)params->data[4].of.i32;
    desc.size.depthOrArrayLayers = (uint32_t)params->data[5].of.i32;
    desc.mipLevelCount         = (uint32_t)params->data[6].of.i32;
    desc.sampleCount           = (uint32_t)params->data[7].of.i32;
    desc.dimension             = map_texture_dim((uint32_t)params->data[8].of.i32);
    desc.format                = map_texture_format((uint32_t)params->data[9].of.i32);
    desc.usage                 = (WGPUTextureUsage)(uint32_t)params->data[10].of.i32;

    WGPUTexture tex = wgpuDeviceCreateTexture(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_textures, tex));
    return NULL;
}

ONYX_DEF(__texture_create_view, (INT, INT, INT, INT, INT, INT, INT), (INT)) {
    WGPUTexture tex = (WGPUTexture)table_get(&g_textures, (uint32_t)params->data[0].of.i32);
    if (!tex) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    uint32_t fmt        = (uint32_t)params->data[1].of.i32;
    uint32_t dim        = (uint32_t)params->data[2].of.i32;
    uint32_t base_mip   = (uint32_t)params->data[3].of.i32;
    uint32_t mip_cnt    = (uint32_t)params->data[4].of.i32;
    uint32_t base_layer = (uint32_t)params->data[5].of.i32;
    uint32_t layer_cnt  = (uint32_t)params->data[6].of.i32;

    WGPUTextureView view = NULL;
    if (fmt == 0 && dim == 0 && base_mip == 0 && mip_cnt == 0 && base_layer == 0 && layer_cnt == 0) {
        view = wgpuTextureCreateView(tex, NULL);
    } else {
        WGPUTextureViewDescriptor desc = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        desc.format          = map_texture_format(fmt);
        desc.dimension       = map_texture_view_dim(dim);
        desc.baseMipLevel    = base_mip;
        desc.mipLevelCount   = mip_cnt ? mip_cnt : WGPU_MIP_LEVEL_COUNT_UNDEFINED;
        desc.baseArrayLayer  = base_layer;
        desc.arrayLayerCount = layer_cnt ? layer_cnt : WGPU_ARRAY_LAYER_COUNT_UNDEFINED;
        view = wgpuTextureCreateView(tex, &desc);
    }
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_texture_views, view));
    return NULL;
}

ONYX_DEF(__texture_destroy, (INT), ()) {
    WGPUTexture tex = (WGPUTexture)table_get(&g_textures, (uint32_t)params->data[0].of.i32);
    if (tex) wgpuTextureDestroy(tex);
    return NULL;
}

ONYX_DEF(__release_texture, (INT), ()) {
    WGPUTexture tex = (WGPUTexture)table_take(&g_textures, (uint32_t)params->data[0].of.i32);
    if (tex) wgpuTextureRelease(tex);
    return NULL;
}

ONYX_DEF(__release_texture_view, (INT), ()) {
    WGPUTextureView view = (WGPUTextureView)table_take(&g_texture_views, (uint32_t)params->data[0].of.i32);
    if (view) wgpuTextureViewRelease(view);
    return NULL;
}

ONYX_DEF(__create_sampler, (INT, INT, INT, INT, INT, INT, INT, FLOAT, FLOAT, INT, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUSamplerDescriptor desc = WGPU_SAMPLER_DESCRIPTOR_INIT;
    desc.addressModeU  = map_address_mode((uint32_t)params->data[1].of.i32);
    desc.addressModeV  = map_address_mode((uint32_t)params->data[2].of.i32);
    desc.addressModeW  = map_address_mode((uint32_t)params->data[3].of.i32);
    desc.magFilter     = map_filter_mode((uint32_t)params->data[4].of.i32);
    desc.minFilter     = map_filter_mode((uint32_t)params->data[5].of.i32);
    desc.mipmapFilter  = map_mipmap_filter_mode((uint32_t)params->data[6].of.i32);
    desc.lodMinClamp   = params->data[7].of.f32;
    desc.lodMaxClamp   = params->data[8].of.f32;
    desc.compare       = map_compare_func((uint32_t)params->data[9].of.i32);
    desc.maxAnisotropy = (uint16_t)params->data[10].of.i32;

    WGPUSampler s = wgpuDeviceCreateSampler(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_samplers, s));
    return NULL;
}

ONYX_DEF(__release_sampler, (INT), ()) {
    WGPUSampler s = (WGPUSampler)table_take(&g_samplers, (uint32_t)params->data[0].of.i32);
    if (s) wgpuSamplerRelease(s);
    return NULL;
}

// ============================================================================
// Bind Group Layouts, Bind Groups, Pipeline Layouts
// ============================================================================

ONYX_DEF(__create_bind_group_layout, (INT, PTR, INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    int32_t count = params->data[4].of.i32;
    const RawBindGroupLayoutEntry *raw = count > 0 ? (const RawBindGroupLayoutEntry *)ONYX_PTR(params->data[3].of.i32) : NULL;
    WGPUBindGroupLayoutEntry *entries = count > 0 ? (WGPUBindGroupLayoutEntry *)calloc((size_t)count, sizeof(WGPUBindGroupLayoutEntry)) : NULL;

    for (int32_t i = 0; i < count; i++) {
        entries[i] = (WGPUBindGroupLayoutEntry)WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
        entries[i].binding    = raw[i].binding;
        entries[i].visibility = (WGPUShaderStage)raw[i].visibility;
        if (raw[i].kind == 1) {
            entries[i].buffer.type             = map_buffer_binding_type(raw[i].buffer_type);
            entries[i].buffer.hasDynamicOffset = raw[i].buffer_has_dynamic_offset != 0;
            entries[i].buffer.minBindingSize   = raw[i].buffer_min_binding_size;
        } else if (raw[i].kind == 2) {
            entries[i].sampler.type = map_sampler_binding_type(raw[i].sampler_type);
        } else if (raw[i].kind == 3) {
            entries[i].texture.sampleType    = map_texture_sample_type(raw[i].texture_sample_type);
            entries[i].texture.viewDimension = map_texture_view_dim(raw[i].texture_view_dimension);
            entries[i].texture.multisampled  = raw[i].texture_multisampled != 0;
        }
    }

    WGPUBindGroupLayoutDescriptor desc = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    desc.label      = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.entryCount = (size_t)count;
    desc.entries    = entries;

    WGPUBindGroupLayout layout = wgpuDeviceCreateBindGroupLayout(device, &desc);
    free(entries);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_bind_group_layouts, layout));
    return NULL;
}

ONYX_DEF(__release_bind_group_layout, (INT), ()) {
    WGPUBindGroupLayout l = (WGPUBindGroupLayout)table_take(&g_bind_group_layouts, (uint32_t)params->data[0].of.i32);
    if (l) wgpuBindGroupLayoutRelease(l);
    return NULL;
}

ONYX_DEF(__create_bind_group, (INT, PTR, INT, INT, PTR, INT), (INT)) {
    WGPUDevice device          = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    WGPUBindGroupLayout layout = (WGPUBindGroupLayout)table_get(&g_bind_group_layouts, (uint32_t)params->data[3].of.i32);
    if (!device || !layout) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    int32_t count = params->data[5].of.i32;
    const RawBindGroupEntry *raw = count > 0 ? (const RawBindGroupEntry *)ONYX_PTR(params->data[4].of.i32) : NULL;
    WGPUBindGroupEntry *entries  = count > 0 ? (WGPUBindGroupEntry *)calloc((size_t)count, sizeof(WGPUBindGroupEntry)) : NULL;

    for (int32_t i = 0; i < count; i++) {
        entries[i] = (WGPUBindGroupEntry)WGPU_BIND_GROUP_ENTRY_INIT;
        entries[i].binding = raw[i].binding;
        if (raw[i].kind == 1) {
            entries[i].buffer = (WGPUBuffer)table_get(&g_buffers, raw[i].handle);
            entries[i].offset = raw[i].offset;
            entries[i].size   = raw[i].size;
        } else if (raw[i].kind == 2) {
            entries[i].sampler = (WGPUSampler)table_get(&g_samplers, raw[i].handle);
        } else if (raw[i].kind == 3) {
            entries[i].textureView = (WGPUTextureView)table_get(&g_texture_views, raw[i].handle);
        }
    }

    WGPUBindGroupDescriptor desc = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    desc.label      = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.layout     = layout;
    desc.entryCount = (size_t)count;
    desc.entries    = entries;

    WGPUBindGroup bg = wgpuDeviceCreateBindGroup(device, &desc);
    free(entries);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_bind_groups, bg));
    return NULL;
}

ONYX_DEF(__release_bind_group, (INT), ()) {
    WGPUBindGroup bg = (WGPUBindGroup)table_take(&g_bind_groups, (uint32_t)params->data[0].of.i32);
    if (bg) wgpuBindGroupRelease(bg);
    return NULL;
}

ONYX_DEF(__create_pipeline_layout, (INT, PTR, INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    int32_t count = params->data[4].of.i32;
    const uint32_t *raw = count > 0 ? (const uint32_t *)ONYX_PTR(params->data[3].of.i32) : NULL;
    WGPUBindGroupLayout *layouts = count > 0 ? (WGPUBindGroupLayout *)calloc((size_t)count, sizeof(WGPUBindGroupLayout)) : NULL;
    for (int32_t i = 0; i < count; i++) {
        layouts[i] = (WGPUBindGroupLayout)table_get(&g_bind_group_layouts, raw[i]);
    }

    WGPUPipelineLayoutDescriptor desc = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    desc.label                = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.bindGroupLayoutCount = (size_t)count;
    desc.bindGroupLayouts     = layouts;

    WGPUPipelineLayout pl = wgpuDeviceCreatePipelineLayout(device, &desc);
    free(layouts);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_pipeline_layouts, pl));
    return NULL;
}

ONYX_DEF(__release_pipeline_layout, (INT), ()) {
    WGPUPipelineLayout pl = (WGPUPipelineLayout)table_take(&g_pipeline_layouts, (uint32_t)params->data[0].of.i32);
    if (pl) wgpuPipelineLayoutRelease(pl);
    return NULL;
}

// ============================================================================
// Compute & Render Pipelines
// ============================================================================

ONYX_DEF(__create_compute_pipeline, (INT, PTR, INT, INT, INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUComputePipelineDescriptor desc = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    desc.label              = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.layout             = (WGPUPipelineLayout)table_get(&g_pipeline_layouts, (uint32_t)params->data[3].of.i32);
    desc.compute.module     = (WGPUShaderModule)table_get(&g_shaders, (uint32_t)params->data[4].of.i32);
    desc.compute.entryPoint = make_string_view(params->data[5].of.i32, params->data[6].of.i32);

    WGPUComputePipeline pipe = wgpuDeviceCreateComputePipeline(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_compute_pipelines, pipe));
    return NULL;
}

ONYX_DEF(__compute_pipeline_get_bind_group_layout, (INT, INT), (INT)) {
    WGPUComputePipeline pipe = (WGPUComputePipeline)table_get(&g_compute_pipelines, (uint32_t)params->data[0].of.i32);
    if (!pipe) { results->data[0] = WASM_I32_VAL(0); return NULL; }
    WGPUBindGroupLayout bgl = wgpuComputePipelineGetBindGroupLayout(pipe, (uint32_t)params->data[1].of.i32);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_bind_group_layouts, bgl));
    return NULL;
}

ONYX_DEF(__release_compute_pipeline, (INT), ()) {
    WGPUComputePipeline pipe = (WGPUComputePipeline)table_take(&g_compute_pipelines, (uint32_t)params->data[0].of.i32);
    if (pipe) wgpuComputePipelineRelease(pipe);
    return NULL;
}

ONYX_DEF(__create_render_pipeline, (INT, PTR, INT, PTR, PTR, INT, PTR, INT, PTR, INT, PTR, INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    const RawRenderPipelineDesc *rdesc = (const RawRenderPipelineDesc *)ONYX_PTR(params->data[3].of.i32);
    int32_t vb_count     = params->data[9].of.i32;
    int32_t attr_count   = params->data[11].of.i32;
    int32_t target_count = params->data[13].of.i32;

    const RawVertexBufferLayout *raw_vbs   = vb_count > 0 ? (const RawVertexBufferLayout *)ONYX_PTR(params->data[8].of.i32) : NULL;
    const RawVertexAttribute *raw_attrs    = attr_count > 0 ? (const RawVertexAttribute *)ONYX_PTR(params->data[10].of.i32) : NULL;
    const RawColorTarget *raw_targets      = target_count > 0 ? (const RawColorTarget *)ONYX_PTR(params->data[12].of.i32) : NULL;

    WGPUVertexAttribute *wattrs = attr_count > 0 ? (WGPUVertexAttribute *)calloc((size_t)attr_count, sizeof(WGPUVertexAttribute)) : NULL;
    for (int32_t i = 0; i < attr_count; i++) {
        wattrs[i].format         = map_vertex_format(raw_attrs[i].format);
        wattrs[i].offset         = raw_attrs[i].offset;
        wattrs[i].shaderLocation = raw_attrs[i].shader_location;
    }

    WGPUVertexBufferLayout *wvbs = vb_count > 0 ? (WGPUVertexBufferLayout *)calloc((size_t)vb_count, sizeof(WGPUVertexBufferLayout)) : NULL;
    for (int32_t i = 0; i < vb_count; i++) {
        wvbs[i].arrayStride    = raw_vbs[i].array_stride;
        wvbs[i].stepMode       = map_step_mode(raw_vbs[i].step_mode);
        wvbs[i].attributeCount = raw_vbs[i].attr_count;
        wvbs[i].attributes     = raw_vbs[i].attr_count > 0 ? &wattrs[raw_vbs[i].attr_start] : NULL;
    }

    WGPUColorTargetState *wtargets = target_count > 0 ? (WGPUColorTargetState *)calloc((size_t)target_count, sizeof(WGPUColorTargetState)) : NULL;
    WGPUBlendState *wblends        = target_count > 0 ? (WGPUBlendState *)calloc((size_t)target_count, sizeof(WGPUBlendState)) : NULL;
    for (int32_t i = 0; i < target_count; i++) {
        wtargets[i] = (WGPUColorTargetState)WGPU_COLOR_TARGET_STATE_INIT;
        wtargets[i].format    = map_texture_format(raw_targets[i].format);
        wtargets[i].writeMask = (WGPUColorWriteMask)raw_targets[i].write_mask;
        if (raw_targets[i].blend_enabled) {
            wblends[i].color.operation = map_blend_op(raw_targets[i].color_op);
            wblends[i].color.srcFactor = map_blend_factor(raw_targets[i].color_src);
            wblends[i].color.dstFactor = map_blend_factor(raw_targets[i].color_dst);
            wblends[i].alpha.operation = map_blend_op(raw_targets[i].alpha_op);
            wblends[i].alpha.srcFactor = map_blend_factor(raw_targets[i].alpha_src);
            wblends[i].alpha.dstFactor = map_blend_factor(raw_targets[i].alpha_dst);
            wtargets[i].blend = &wblends[i];
        }
    }

    WGPURenderPipelineDescriptor desc = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    desc.label             = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.layout            = (WGPUPipelineLayout)table_get(&g_pipeline_layouts, rdesc->layout);
    desc.vertex.module     = (WGPUShaderModule)table_get(&g_shaders, rdesc->vertex_module);
    desc.vertex.entryPoint = make_string_view(params->data[4].of.i32, params->data[5].of.i32);
    desc.vertex.bufferCount = (size_t)vb_count;
    desc.vertex.buffers     = wvbs;

    desc.primitive.topology  = map_topology(rdesc->topology);
    desc.primitive.frontFace = map_front_face(rdesc->front_face);
    desc.primitive.cullMode  = map_cull_mode(rdesc->cull_mode);

    desc.multisample.count = rdesc->sample_count ? rdesc->sample_count : 1;
    desc.multisample.mask  = 0xFFFFFFFF;

    WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
    if (rdesc->fragment_module != 0) {
        frag.module      = (WGPUShaderModule)table_get(&g_shaders, rdesc->fragment_module);
        frag.entryPoint  = make_string_view(params->data[6].of.i32, params->data[7].of.i32);
        frag.targetCount = (size_t)target_count;
        frag.targets     = wtargets;
        desc.fragment    = &frag;
    }

    WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
    if (rdesc->depth_enabled) {
        depth.format            = map_texture_format(rdesc->depth_format);
        depth.depthWriteEnabled = rdesc->depth_write_enabled ? WGPUOptionalBool_True : WGPUOptionalBool_False;
        depth.depthCompare      = map_compare_func(rdesc->depth_compare);
        desc.depthStencil       = &depth;
    }

    WGPURenderPipeline pipe = wgpuDeviceCreateRenderPipeline(device, &desc);
    free(wattrs);
    free(wvbs);
    free(wtargets);
    free(wblends);

    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_render_pipelines, pipe));
    return NULL;
}

ONYX_DEF(__render_pipeline_get_bind_group_layout, (INT, INT), (INT)) {
    WGPURenderPipeline pipe = (WGPURenderPipeline)table_get(&g_render_pipelines, (uint32_t)params->data[0].of.i32);
    if (!pipe) { results->data[0] = WASM_I32_VAL(0); return NULL; }
    WGPUBindGroupLayout bgl = wgpuRenderPipelineGetBindGroupLayout(pipe, (uint32_t)params->data[1].of.i32);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_bind_group_layouts, bgl));
    return NULL;
}

ONYX_DEF(__release_render_pipeline, (INT), ()) {
    WGPURenderPipeline pipe = (WGPURenderPipeline)table_take(&g_render_pipelines, (uint32_t)params->data[0].of.i32);
    if (pipe) wgpuRenderPipelineRelease(pipe);
    return NULL;
}

// ============================================================================
// Queue Operations
// ============================================================================

ONYX_DEF(__queue_write_buffer, (INT, INT, LONG, PTR, INT), ()) {
    WGPUQueue queue = (WGPUQueue)table_get(&g_queues, (uint32_t)params->data[0].of.i32);
    WGPUBuffer buf  = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[1].of.i32);
    if (!queue || !buf || params->data[4].of.i32 <= 0) return NULL;
    wgpuQueueWriteBuffer(
        queue, buf,
        (uint64_t)params->data[2].of.i64,
        ONYX_PTR(params->data[3].of.i32),
        (size_t)params->data[4].of.i32
    );
    return NULL;
}

ONYX_DEF(__queue_write_texture, (INT, INT, INT, INT, INT, INT, INT, INT, INT, INT, INT, PTR, INT), ()) {
    WGPUQueue queue = (WGPUQueue)table_get(&g_queues, (uint32_t)params->data[0].of.i32);
    WGPUTexture tex = (WGPUTexture)table_get(&g_textures, (uint32_t)params->data[1].of.i32);
    if (!queue || !tex || params->data[12].of.i32 <= 0) return NULL;

    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture  = tex;
    dst.mipLevel = (uint32_t)params->data[2].of.i32;
    dst.origin.x = (uint32_t)params->data[3].of.i32;
    dst.origin.y = (uint32_t)params->data[4].of.i32;
    dst.origin.z = (uint32_t)params->data[5].of.i32;

    WGPUExtent3D extent = WGPU_EXTENT_3D_INIT;
    extent.width              = (uint32_t)params->data[6].of.i32;
    extent.height             = (uint32_t)params->data[7].of.i32;
    extent.depthOrArrayLayers = (uint32_t)params->data[8].of.i32;

    WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    layout.bytesPerRow  = (uint32_t)params->data[9].of.i32;
    layout.rowsPerImage = (uint32_t)params->data[10].of.i32;
    if (layout.rowsPerImage == 0) layout.rowsPerImage = extent.height;

    wgpuQueueWriteTexture(
        queue, &dst,
        ONYX_PTR(params->data[11].of.i32),
        (size_t)params->data[12].of.i32,
        &layout, &extent
    );
    return NULL;
}

ONYX_DEF(__queue_submit, (INT, PTR, INT), ()) {
    WGPUQueue queue = (WGPUQueue)table_get(&g_queues, (uint32_t)params->data[0].of.i32);
    int32_t count   = params->data[2].of.i32;
    if (!queue || count <= 0) return NULL;

    const uint32_t *raw = (const uint32_t *)ONYX_PTR(params->data[1].of.i32);
    WGPUCommandBuffer *cmds = (WGPUCommandBuffer *)calloc((size_t)count, sizeof(WGPUCommandBuffer));
    for (int32_t i = 0; i < count; i++) {
        cmds[i] = (WGPUCommandBuffer)table_get(&g_command_buffers, raw[i]);
    }
    wgpuQueueSubmit(queue, (size_t)count, cmds);
    free(cmds);
    return NULL;
}

// ============================================================================
// Command Encoder & Passes
// ============================================================================

ONYX_DEF(__create_command_encoder, (INT, PTR, INT), (INT)) {
    WGPUDevice device = (WGPUDevice)table_get(&g_devices, (uint32_t)params->data[0].of.i32);
    if (!device) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUCommandEncoderDescriptor desc = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    desc.label = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(device, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_command_encoders, enc));
    return NULL;
}

ONYX_DEF(__command_encoder_copy_buffer_to_buffer, (INT, INT, LONG, INT, LONG, LONG), ()) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    WGPUBuffer src         = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[1].of.i32);
    WGPUBuffer dst         = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[3].of.i32);
    if (!enc || !src || !dst) return NULL;
    wgpuCommandEncoderCopyBufferToBuffer(
        enc, src, (uint64_t)params->data[2].of.i64,
        dst, (uint64_t)params->data[4].of.i64,
        (uint64_t)params->data[5].of.i64
    );
    return NULL;
}

ONYX_DEF(__command_encoder_copy_texture_to_buffer, (INT, INT, INT, INT, INT, INT, INT, LONG, INT, INT, INT, INT, INT), ()) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    WGPUTexture tex        = (WGPUTexture)table_get(&g_textures, (uint32_t)params->data[1].of.i32);
    WGPUBuffer buf         = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[6].of.i32);
    if (!enc || !tex || !buf) return NULL;

    WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    src.texture  = tex;
    src.mipLevel = (uint32_t)params->data[2].of.i32;
    src.origin.x = (uint32_t)params->data[3].of.i32;
    src.origin.y = (uint32_t)params->data[4].of.i32;
    src.origin.z = (uint32_t)params->data[5].of.i32;

    WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    dst.buffer              = buf;
    dst.layout.offset       = (uint64_t)params->data[7].of.i64;
    dst.layout.bytesPerRow  = (uint32_t)params->data[8].of.i32;
    dst.layout.rowsPerImage = (uint32_t)params->data[9].of.i32;

    WGPUExtent3D extent = WGPU_EXTENT_3D_INIT;
    extent.width              = (uint32_t)params->data[10].of.i32;
    extent.height             = (uint32_t)params->data[11].of.i32;
    extent.depthOrArrayLayers = (uint32_t)params->data[12].of.i32;
    if (dst.layout.rowsPerImage == 0) dst.layout.rowsPerImage = extent.height;

    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &extent);
    return NULL;
}

ONYX_DEF(__command_encoder_copy_buffer_to_texture, (INT, INT, LONG, INT, INT, INT, INT, INT, INT, INT, INT, INT, INT), ()) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    WGPUBuffer buf         = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[1].of.i32);
    WGPUTexture tex        = (WGPUTexture)table_get(&g_textures, (uint32_t)params->data[5].of.i32);
    if (!enc || !buf || !tex) return NULL;

    WGPUTexelCopyBufferInfo src = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    src.buffer              = buf;
    src.layout.offset       = (uint64_t)params->data[2].of.i64;
    src.layout.bytesPerRow  = (uint32_t)params->data[3].of.i32;
    src.layout.rowsPerImage = (uint32_t)params->data[4].of.i32;

    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture  = tex;
    dst.mipLevel = (uint32_t)params->data[6].of.i32;
    dst.origin.x = (uint32_t)params->data[7].of.i32;
    dst.origin.y = (uint32_t)params->data[8].of.i32;
    dst.origin.z = (uint32_t)params->data[9].of.i32;

    WGPUExtent3D extent = WGPU_EXTENT_3D_INIT;
    extent.width              = (uint32_t)params->data[10].of.i32;
    extent.height             = (uint32_t)params->data[11].of.i32;
    extent.depthOrArrayLayers = (uint32_t)params->data[12].of.i32;
    if (src.layout.rowsPerImage == 0) src.layout.rowsPerImage = extent.height;

    wgpuCommandEncoderCopyBufferToTexture(enc, &src, &dst, &extent);
    return NULL;
}

ONYX_DEF(__command_encoder_begin_compute_pass, (INT, PTR, INT), (INT)) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    if (!enc) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUComputePassDescriptor desc = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
    desc.label = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    WGPUComputePassEncoder pass = wgpuCommandEncoderBeginComputePass(enc, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_compute_passes, pass));
    return NULL;
}

ONYX_DEF(__command_encoder_begin_render_pass, (INT, PTR, INT, PTR, INT, PTR), (INT)) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    if (!enc) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    int32_t color_count = params->data[4].of.i32;
    const RawRenderPassColorAttachment *raw_colors = color_count > 0 ? (const RawRenderPassColorAttachment *)ONYX_PTR(params->data[3].of.i32) : NULL;
    const RawRenderPassDepthStencil *raw_depth     = (const RawRenderPassDepthStencil *)ONYX_PTR(params->data[5].of.i32);

    WGPURenderPassColorAttachment *wcolors = color_count > 0 ? (WGPURenderPassColorAttachment *)calloc((size_t)color_count, sizeof(WGPURenderPassColorAttachment)) : NULL;
    for (int32_t i = 0; i < color_count; i++) {
        wcolors[i] = (WGPURenderPassColorAttachment)WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        wcolors[i].view          = (WGPUTextureView)table_get(&g_texture_views, raw_colors[i].view);
        wcolors[i].resolveTarget = (WGPUTextureView)table_get(&g_texture_views, raw_colors[i].resolve_target);
        wcolors[i].loadOp        = map_load_op(raw_colors[i].load_op);
        wcolors[i].storeOp       = map_store_op(raw_colors[i].store_op);
        wcolors[i].clearValue.r  = raw_colors[i].clear_r;
        wcolors[i].clearValue.g  = raw_colors[i].clear_g;
        wcolors[i].clearValue.b  = raw_colors[i].clear_b;
        wcolors[i].clearValue.a  = raw_colors[i].clear_a;
    }

    WGPURenderPassDescriptor desc = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    desc.label                = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    desc.colorAttachmentCount = (size_t)color_count;
    desc.colorAttachments     = wcolors;

    WGPURenderPassDepthStencilAttachment wdepth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    if (raw_depth && raw_depth->enabled) {
        wdepth.view            = (WGPUTextureView)table_get(&g_texture_views, raw_depth->view);
        wdepth.depthLoadOp     = map_load_op(raw_depth->depth_load_op);
        wdepth.depthStoreOp    = map_store_op(raw_depth->depth_store_op);
        wdepth.depthClearValue = raw_depth->depth_clear_value;
        wdepth.depthReadOnly   = raw_depth->depth_read_only != 0;
        desc.depthStencilAttachment = &wdepth;
    }

    WGPURenderPassEncoder pass = wgpuCommandEncoderBeginRenderPass(enc, &desc);
    free(wcolors);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_render_passes, pass));
    return NULL;
}

ONYX_DEF(__command_encoder_finish, (INT, PTR, INT), (INT)) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_get(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    if (!enc) { results->data[0] = WASM_I32_VAL(0); return NULL; }

    WGPUCommandBufferDescriptor desc = WGPU_COMMAND_BUFFER_DESCRIPTOR_INIT;
    desc.label = make_string_view(params->data[1].of.i32, params->data[2].of.i32);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, &desc);
    results->data[0] = WASM_I32_VAL((int32_t)table_insert(&g_command_buffers, cmd));
    return NULL;
}

ONYX_DEF(__release_command_encoder, (INT), ()) {
    WGPUCommandEncoder enc = (WGPUCommandEncoder)table_take(&g_command_encoders, (uint32_t)params->data[0].of.i32);
    if (enc) wgpuCommandEncoderRelease(enc);
    return NULL;
}

ONYX_DEF(__release_command_buffer, (INT), ()) {
    WGPUCommandBuffer cmd = (WGPUCommandBuffer)table_take(&g_command_buffers, (uint32_t)params->data[0].of.i32);
    if (cmd) wgpuCommandBufferRelease(cmd);
    return NULL;
}

// ============================================================================
// Compute Pass Encoder
// ============================================================================

ONYX_DEF(__compute_pass_set_pipeline, (INT, INT), ()) {
    WGPUComputePassEncoder pass = (WGPUComputePassEncoder)table_get(&g_compute_passes, (uint32_t)params->data[0].of.i32);
    WGPUComputePipeline pipe    = (WGPUComputePipeline)table_get(&g_compute_pipelines, (uint32_t)params->data[1].of.i32);
    if (pass && pipe) wgpuComputePassEncoderSetPipeline(pass, pipe);
    return NULL;
}

ONYX_DEF(__compute_pass_set_bind_group, (INT, INT, INT, PTR, INT), ()) {
    WGPUComputePassEncoder pass = (WGPUComputePassEncoder)table_get(&g_compute_passes, (uint32_t)params->data[0].of.i32);
    WGPUBindGroup bg            = (WGPUBindGroup)table_get(&g_bind_groups, (uint32_t)params->data[2].of.i32);
    if (!pass || !bg) return NULL;
    int32_t dyn_count = params->data[4].of.i32;
    const uint32_t *dyn_offs = dyn_count > 0 ? (const uint32_t *)ONYX_PTR(params->data[3].of.i32) : NULL;
    wgpuComputePassEncoderSetBindGroup(pass, (uint32_t)params->data[1].of.i32, bg, (size_t)dyn_count, dyn_offs);
    return NULL;
}

ONYX_DEF(__compute_pass_dispatch_workgroups, (INT, INT, INT, INT), ()) {
    WGPUComputePassEncoder pass = (WGPUComputePassEncoder)table_get(&g_compute_passes, (uint32_t)params->data[0].of.i32);
    if (pass) {
        wgpuComputePassEncoderDispatchWorkgroups(
            pass,
            (uint32_t)params->data[1].of.i32,
            (uint32_t)params->data[2].of.i32,
            (uint32_t)params->data[3].of.i32
        );
    }
    return NULL;
}

ONYX_DEF(__compute_pass_end, (INT), ()) {
    WGPUComputePassEncoder pass = (WGPUComputePassEncoder)table_get(&g_compute_passes, (uint32_t)params->data[0].of.i32);
    if (pass) wgpuComputePassEncoderEnd(pass);
    return NULL;
}

ONYX_DEF(__release_compute_pass, (INT), ()) {
    WGPUComputePassEncoder pass = (WGPUComputePassEncoder)table_take(&g_compute_passes, (uint32_t)params->data[0].of.i32);
    if (pass) wgpuComputePassEncoderRelease(pass);
    return NULL;
}

// ============================================================================
// Render Pass Encoder
// ============================================================================

ONYX_DEF(__render_pass_set_pipeline, (INT, INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    WGPURenderPipeline pipe    = (WGPURenderPipeline)table_get(&g_render_pipelines, (uint32_t)params->data[1].of.i32);
    if (pass && pipe) wgpuRenderPassEncoderSetPipeline(pass, pipe);
    return NULL;
}

ONYX_DEF(__render_pass_set_bind_group, (INT, INT, INT, PTR, INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    WGPUBindGroup bg           = (WGPUBindGroup)table_get(&g_bind_groups, (uint32_t)params->data[2].of.i32);
    if (!pass || !bg) return NULL;
    int32_t dyn_count = params->data[4].of.i32;
    const uint32_t *dyn_offs = dyn_count > 0 ? (const uint32_t *)ONYX_PTR(params->data[3].of.i32) : NULL;
    wgpuRenderPassEncoderSetBindGroup(pass, (uint32_t)params->data[1].of.i32, bg, (size_t)dyn_count, dyn_offs);
    return NULL;
}

ONYX_DEF(__render_pass_set_vertex_buffer, (INT, INT, INT, LONG, LONG), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    WGPUBuffer buf             = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[2].of.i32);
    if (pass && buf) {
        wgpuRenderPassEncoderSetVertexBuffer(
            pass,
            (uint32_t)params->data[1].of.i32,
            buf,
            (uint64_t)params->data[3].of.i64,
            (uint64_t)params->data[4].of.i64
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_set_index_buffer, (INT, INT, INT, LONG, LONG), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    WGPUBuffer buf             = (WGPUBuffer)table_get(&g_buffers, (uint32_t)params->data[1].of.i32);
    if (pass && buf) {
        wgpuRenderPassEncoderSetIndexBuffer(
            pass, buf,
            map_index_format((uint32_t)params->data[2].of.i32),
            (uint64_t)params->data[3].of.i64,
            (uint64_t)params->data[4].of.i64
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_set_viewport, (INT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT, FLOAT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) {
        wgpuRenderPassEncoderSetViewport(
            pass,
            params->data[1].of.f32,
            params->data[2].of.f32,
            params->data[3].of.f32,
            params->data[4].of.f32,
            params->data[5].of.f32,
            params->data[6].of.f32
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_set_scissor_rect, (INT, INT, INT, INT, INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) {
        wgpuRenderPassEncoderSetScissorRect(
            pass,
            (uint32_t)params->data[1].of.i32,
            (uint32_t)params->data[2].of.i32,
            (uint32_t)params->data[3].of.i32,
            (uint32_t)params->data[4].of.i32
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_draw, (INT, INT, INT, INT, INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) {
        wgpuRenderPassEncoderDraw(
            pass,
            (uint32_t)params->data[1].of.i32,
            (uint32_t)params->data[2].of.i32,
            (uint32_t)params->data[3].of.i32,
            (uint32_t)params->data[4].of.i32
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_draw_indexed, (INT, INT, INT, INT, INT, INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) {
        wgpuRenderPassEncoderDrawIndexed(
            pass,
            (uint32_t)params->data[1].of.i32,
            (uint32_t)params->data[2].of.i32,
            (uint32_t)params->data[3].of.i32,
            params->data[4].of.i32,
            (uint32_t)params->data[5].of.i32
        );
    }
    return NULL;
}

ONYX_DEF(__render_pass_end, (INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_get(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) wgpuRenderPassEncoderEnd(pass);
    return NULL;
}

ONYX_DEF(__release_render_pass, (INT), ()) {
    WGPURenderPassEncoder pass = (WGPURenderPassEncoder)table_take(&g_render_passes, (uint32_t)params->data[0].of.i32);
    if (pass) wgpuRenderPassEncoderRelease(pass);
    return NULL;
}

// ============================================================================
// Frame Loop Helper
// ============================================================================

ONYX_DEF(__request_animation_frame, (INT), ()) {
    uint32_t cb_id = (uint32_t)params->data[0].of.i32;
    dispatch_single_callback(cb_id, 0, 0);
    return NULL;
}

// ============================================================================
// Onyx Library Export Table
// ============================================================================

ONYX_LIBRARY {
    ONYX_FUNC(__create_instance)
    ONYX_FUNC(__release_instance)
    ONYX_FUNC(__instance_process_events)

    ONYX_FUNC(__create_surface_from_canvas)
    ONYX_FUNC(__create_surface_from_xlib)
    ONYX_FUNC(__create_surface_from_wayland)
    ONYX_FUNC(__create_surface_from_metal_layer)
    ONYX_FUNC(__create_surface_from_windows_hwnd)
    ONYX_FUNC(__create_surface_from_glfw_window)
    ONYX_FUNC(__surface_configure)
    ONYX_FUNC(__surface_get_preferred_format)
    ONYX_FUNC(__surface_get_current_texture)
    ONYX_FUNC(__surface_present)
    ONYX_FUNC(__release_surface)

    ONYX_FUNC(__request_adapter)
    ONYX_FUNC(__release_adapter)
    ONYX_FUNC(__request_device)
    ONYX_FUNC(__device_get_queue)
    ONYX_FUNC(__device_poll)
    ONYX_FUNC(__release_device)
    ONYX_FUNC(__release_queue)

    ONYX_FUNC(__create_shader_module_wgsl)
    ONYX_FUNC(__release_shader_module)

    ONYX_FUNC(__create_buffer)
    ONYX_FUNC(__buffer_get_size)
    ONYX_FUNC(__buffer_map_async)
    ONYX_FUNC(__buffer_read_mapped)
    ONYX_FUNC(__buffer_write_mapped)
    ONYX_FUNC(__buffer_unmap)
    ONYX_FUNC(__buffer_destroy)
    ONYX_FUNC(__release_buffer)

    ONYX_FUNC(__create_texture)
    ONYX_FUNC(__texture_create_view)
    ONYX_FUNC(__texture_destroy)
    ONYX_FUNC(__release_texture)
    ONYX_FUNC(__release_texture_view)
    ONYX_FUNC(__create_sampler)
    ONYX_FUNC(__release_sampler)

    ONYX_FUNC(__create_bind_group_layout)
    ONYX_FUNC(__release_bind_group_layout)
    ONYX_FUNC(__create_bind_group)
    ONYX_FUNC(__release_bind_group)
    ONYX_FUNC(__create_pipeline_layout)
    ONYX_FUNC(__release_pipeline_layout)

    ONYX_FUNC(__create_compute_pipeline)
    ONYX_FUNC(__compute_pipeline_get_bind_group_layout)
    ONYX_FUNC(__release_compute_pipeline)
    ONYX_FUNC(__create_render_pipeline)
    ONYX_FUNC(__render_pipeline_get_bind_group_layout)
    ONYX_FUNC(__release_render_pipeline)

    ONYX_FUNC(__queue_write_buffer)
    ONYX_FUNC(__queue_write_texture)
    ONYX_FUNC(__queue_submit)

    ONYX_FUNC(__create_command_encoder)
    ONYX_FUNC(__command_encoder_copy_buffer_to_buffer)
    ONYX_FUNC(__command_encoder_copy_texture_to_buffer)
    ONYX_FUNC(__command_encoder_copy_buffer_to_texture)
    ONYX_FUNC(__command_encoder_begin_compute_pass)
    ONYX_FUNC(__command_encoder_begin_render_pass)
    ONYX_FUNC(__command_encoder_finish)
    ONYX_FUNC(__release_command_encoder)
    ONYX_FUNC(__release_command_buffer)

    ONYX_FUNC(__compute_pass_set_pipeline)
    ONYX_FUNC(__compute_pass_set_bind_group)
    ONYX_FUNC(__compute_pass_dispatch_workgroups)
    ONYX_FUNC(__compute_pass_end)
    ONYX_FUNC(__release_compute_pass)

    ONYX_FUNC(__render_pass_set_pipeline)
    ONYX_FUNC(__render_pass_set_bind_group)
    ONYX_FUNC(__render_pass_set_vertex_buffer)
    ONYX_FUNC(__render_pass_set_index_buffer)
    ONYX_FUNC(__render_pass_set_viewport)
    ONYX_FUNC(__render_pass_set_scissor_rect)
    ONYX_FUNC(__render_pass_draw)
    ONYX_FUNC(__render_pass_draw_indexed)
    ONYX_FUNC(__render_pass_end)
    ONYX_FUNC(__release_render_pass)

    ONYX_FUNC(__request_animation_frame)

    NULL
};
