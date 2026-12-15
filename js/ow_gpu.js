// ============================================================================
// ow_gpu Web Backend (Browser WebGPU API -> Onyx WASM #foreign "onyx_ow_gpu")
// ============================================================================

Onyx.register_module("onyx_ow_gpu", function(instance) {
    function makeTable() {
        const items = [];
        return {
            insert(obj) {
                if (!obj) return 0;
                for (let i = 0; i < items.length; i++) {
                    if (items[i] === null) {
                        items[i] = obj;
                        return i + 1;
                    }
                }
                items.push(obj);
                return items.length;
            },
            get(h) {
                if (!h || h > items.length) return null;
                return items[h - 1];
            },
            take(h) {
                if (!h || h > items.length) return null;
                const obj = items[h - 1];
                items[h - 1] = null;
                return obj;
            }
        };
    }

    const instances        = makeTable();
    const adapters         = makeTable();
    const devices          = makeTable();
    const queues           = makeTable();
    const surfaces         = makeTable();
    const shaders          = makeTable();
    const buffers          = makeTable();
    const textures         = makeTable();
    const textureViews     = makeTable();
    const samplers         = makeTable();
    const bindGroupLayouts = makeTable();
    const bindGroups       = makeTable();
    const pipelineLayouts  = makeTable();
    const computePipelines = makeTable();
    const renderPipelines  = makeTable();
    const commandEncoders  = makeTable();
    const computePasses    = makeTable();
    const renderPasses     = makeTable();
    const commandBuffers   = makeTable();

    const WHOLE_SIZE = 0xffffffffffffffffn;

    function readStr(ptr, len) {
        if (!ptr || len <= 0) return "";
        return instance.extract_string(ptr, len);
    }

    function dispatchCallback(cb_id, status, value) {
        const fn = instance.instance && instance.instance.exports.__ow_gpu_dispatch_callback;
        if (fn) fn(cb_id >>> 0, status >>> 0, value >>> 0);
    }

    // ---- Enum Mappings ----

    const TEXTURE_FORMATS = {
        1: "r8unorm",
        2: "rg8unorm",
        3: "rgba8unorm",
        4: "rgba8unorm-srgb",
        5: "bgra8unorm",
        6: "bgra8unorm-srgb",
        7: "r16float",
        8: "rg16float",
        9: "rgba16float",
        10: "r32float",
        11: "rg32float",
        12: "rgba32float",
        13: "r32uint",
        14: "rgba32uint",
        15: "depth16unorm",
        16: "depth24plus",
        17: "depth24plus-stencil8",
        18: "depth32float",
    };

    const FORMAT_TO_ID = {};
    for (const k in TEXTURE_FORMATS) FORMAT_TO_ID[TEXTURE_FORMATS[k]] = Number(k);

    const TEXTURE_DIMS      = { 1: "1d", 2: "2d", 3: "3d" };
    const TEXTURE_VIEW_DIMS = { 1: "1d", 2: "2d", 3: "2d-array", 4: "cube", 5: "cube-array", 6: "3d" };
    const ADDRESS_MODES     = { 0: "clamp-to-edge", 1: "repeat", 2: "mirror-repeat" };
    const FILTER_MODES      = { 0: "nearest", 1: "linear" };
    const COMPARE_FUNCS     = {
        1: "never", 2: "less", 3: "equal", 4: "less-equal",
        5: "greater", 6: "not-equal", 7: "greater-equal", 8: "always"
    };
    const TOPOLOGIES        = { 0: "point-list", 1: "line-list", 2: "line-strip", 3: "triangle-list", 4: "triangle-strip" };
    const FRONT_FACES       = { 0: "ccw", 1: "cw" };
    const CULL_MODES        = { 0: "none", 1: "front", 2: "back" };
    const LOAD_OPS          = { 1: "load", 2: "clear" };
    const STORE_OPS         = { 1: "store", 2: "discard" };
    const INDEX_FORMATS     = { 1: "uint16", 2: "uint32" };
    const STEP_MODES        = { 0: "vertex", 1: "instance" };
    const VERTEX_FORMATS    = {
        1: "float32", 2: "float32x2", 3: "float32x3", 4: "float32x4",
        5: "uint32",  6: "uint32x2",  7: "uint32x3",  8: "uint32x4",
        9: "sint32",  10: "sint32x2", 11: "sint32x3", 12: "sint32x4",
        13: "unorm8x4"
    };
    const BUF_BIND_TYPES    = { 1: "uniform", 2: "storage", 3: "read-only-storage" };
    const SAMP_BIND_TYPES   = { 1: "filtering", 2: "non-filtering", 3: "comparison" };
    const TEX_SAMPLE_TYPES  = { 1: "float", 2: "unfilterable-float", 3: "depth", 4: "sint", 5: "uint" };
    const BLEND_FACTORS     = {
        0: "zero", 1: "one", 2: "src", 3: "one-minus-src",
        4: "src-alpha", 5: "one-minus-src-alpha",
        6: "dst", 7: "one-minus-dst", 8: "dst-alpha", 9: "one-minus-dst-alpha"
    };
    const BLEND_OPS         = { 0: "add", 1: "subtract", 2: "reverse-subtract", 3: "min", 4: "max" };
    const ALPHA_MODES       = { 0: "opaque", 1: "opaque", 2: "premultiplied" };
    const POWER_PREFS       = { 1: "low-power", 2: "high-performance" };

    return {
        // ---- Instance ----
        __create_instance: function() {
            if (typeof navigator === "undefined" || !navigator.gpu) {
                if (typeof isSecureContext !== "undefined" && !isSecureContext) {
                    console.error("[ow_gpu] WebGPU requires a Secure Context (HTTPS or http://localhost). Current origin:", typeof location !== "undefined" ? location.href : "unknown");
                } else {
                    console.error("[ow_gpu] WebGPU (navigator.gpu) is unavailable. On Linux Chrome/Chromium, enable chrome://flags/#enable-unsafe-webgpu (or launch with --enable-unsafe-webgpu --enable-features=Vulkan); on Firefox, set dom.webgpu.enabled=true in about:config.");
                }
                return 0;
            }
            return instances.insert({ gpu: navigator.gpu });
        },
        __release_instance: function(inst) { instances.take(inst); },
        __instance_process_events: function(inst) { /* no-op on web */ },

        // ---- Surfaces ----
        __create_surface_from_canvas: function(inst, sel_ptr, sel_len) {
            const selector = readStr(sel_ptr, sel_len);
            if (typeof document === "undefined") return 0;
            let canvas = document.querySelector(selector);
            if (!canvas && !selector.startsWith("#") && !selector.startsWith(".")) {
                canvas = document.getElementById(selector);
            }
            if (!canvas) {
                console.error("[ow_gpu] Canvas not found for selector:", selector);
                return 0;
            }
            const context = canvas.getContext("webgpu");
            if (!context) {
                console.error("[ow_gpu] Failed to acquire 'webgpu' context on canvas:", selector);
                return 0;
            }
            return surfaces.insert({ canvas, context });
        },
        __create_surface_from_xlib: function() { return 0; },
        __create_surface_from_wayland: function() { return 0; },
        __create_surface_from_metal_layer: function() { return 0; },
        __create_surface_from_windows_hwnd: function() { return 0; },
        __create_surface_from_glfw_window: function() { return 0; },

        __surface_configure: function(surface_h, device_h, format, usage, width, height, present_mode, alpha_mode) {
            const surf = surfaces.get(surface_h);
            const device = devices.get(device_h);
            if (!surf || !device) return;
            if (width > 0 && height > 0) {
                surf.canvas.width = width;
                surf.canvas.height = height;
            }
            surf.context.configure({
                device: device,
                format: TEXTURE_FORMATS[format] || navigator.gpu.getPreferredCanvasFormat(),
                usage: usage >>> 0,
                alphaMode: ALPHA_MODES[alpha_mode] || "opaque",
            });
        },

        __surface_get_preferred_format: function(surface_h, adapter_h) {
            if (typeof navigator !== "undefined" && navigator.gpu) {
                const fmt = navigator.gpu.getPreferredCanvasFormat();
                return FORMAT_TO_ID[fmt] || 5;
            }
            return 5;
        },

        __surface_get_current_texture: function(surface_h) {
            const surf = surfaces.get(surface_h);
            if (!surf) return 0;
            const tex = surf.context.getCurrentTexture();
            return textures.insert(tex);
        },

        __surface_present: function(surface_h) {
            // Browser compositor presents automatically.
        },

        __release_surface: function(surface_h) {
            const surf = surfaces.take(surface_h);
            if (surf && surf.context) surf.context.unconfigure();
        },

        // ---- Adapter & Device ----
        __request_adapter: function(inst_h, surface_h, power_pref, force_fallback, cb_id) {
            const inst = instances.get(inst_h);
            if (!inst) {
                dispatchCallback(cb_id, 1, 0);
                return;
            }
            const opts = {};
            if (POWER_PREFS[power_pref]) opts.powerPreference = POWER_PREFS[power_pref];
            if (force_fallback) opts.forceFallbackAdapter = true;

            inst.gpu.requestAdapter(opts).then(adapter => {
                if (adapter) {
                    dispatchCallback(cb_id, 0, adapters.insert(adapter));
                } else {
                    dispatchCallback(cb_id, 1, 0);
                }
            }).catch(err => {
                console.error("[ow_gpu] requestAdapter error:", err);
                dispatchCallback(cb_id, 1, 0);
            });
        },

        __release_adapter: function(adapter_h) { adapters.take(adapter_h); },

        __request_device: function(adapter_h, label_ptr, label_len, cb_id) {
            const adapter = adapters.get(adapter_h);
            if (!adapter) {
                dispatchCallback(cb_id, 1, 0);
                return;
            }
            const label = readStr(label_ptr, label_len);
            const desc = label ? { label } : {};
            adapter.requestDevice(desc).then(device => {
                if (device) {
                    device.addEventListener("uncapturederror", e => {
                        console.error("[ow_gpu] uncaptured error:", e.error && e.error.message);
                    });
                    dispatchCallback(cb_id, 0, devices.insert(device));
                } else {
                    dispatchCallback(cb_id, 1, 0);
                }
            }).catch(err => {
                console.error("[ow_gpu] requestDevice error:", err);
                dispatchCallback(cb_id, 1, 0);
            });
        },

        __device_get_queue: function(device_h) {
            const device = devices.get(device_h);
            if (!device) return 0;
            return queues.insert(device.queue);
        },

        __device_poll: function(device_h, wait) {
            // Browser event loop drives GPU completion asynchronously.
            return 1;
        },

        __release_device: function(device_h) {
            const device = devices.take(device_h);
            if (device) device.destroy();
        },

        __release_queue: function(queue_h) { queues.take(queue_h); },

        // ---- Shaders ----
        __create_shader_module_wgsl: function(device_h, label_ptr, label_len, code_ptr, code_len) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const desc = { code: readStr(code_ptr, code_len) };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return shaders.insert(device.createShaderModule(desc));
        },

        __release_shader_module: function(shader_h) { shaders.take(shader_h); },

        // ---- Buffers ----
        __create_buffer: function(device_h, label_ptr, label_len, size, usage, mapped_at_creation) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const desc = {
                size: Number(size),
                usage: usage >>> 0,
                mappedAtCreation: !!mapped_at_creation,
            };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return buffers.insert(device.createBuffer(desc));
        },

        __buffer_get_size: function(buffer_h) {
            const buf = buffers.get(buffer_h);
            return BigInt(buf ? buf.size : 0);
        },

        __buffer_map_async: function(buffer_h, mode, offset, size, cb_id) {
            const buf = buffers.get(buffer_h);
            if (!buf) {
                dispatchCallback(cb_id, 1, 0);
                return;
            }
            const offNum = Number(offset);
            const sizeArg = (size === WHOLE_SIZE) ? undefined : Number(size);
            buf.mapAsync(mode >>> 0, offNum, sizeArg).then(() => {
                dispatchCallback(cb_id, 0, 0);
            }).catch(err => {
                console.error("[ow_gpu] buffer.mapAsync error:", err);
                dispatchCallback(cb_id, 1, 0);
            });
        },

        __buffer_read_mapped: function(buffer_h, offset, dst_ptr, dst_len) {
            const buf = buffers.get(buffer_h);
            if (!buf || !dst_ptr || dst_len <= 0) return 0;
            const range = buf.getMappedRange(Number(offset), dst_len);
            const dst = new Uint8Array(instance.memory.buffer, dst_ptr, dst_len);
            dst.set(new Uint8Array(range));
            return 1;
        },

        __buffer_write_mapped: function(buffer_h, offset, src_ptr, src_len) {
            const buf = buffers.get(buffer_h);
            if (!buf || !src_ptr || src_len <= 0) return 0;
            const range = buf.getMappedRange(Number(offset), src_len);
            const src = new Uint8Array(instance.memory.buffer, src_ptr, src_len);
            new Uint8Array(range).set(src);
            return 1;
        },

        __buffer_unmap: function(buffer_h) {
            const buf = buffers.get(buffer_h);
            if (buf) buf.unmap();
        },

        __buffer_destroy: function(buffer_h) {
            const buf = buffers.get(buffer_h);
            if (buf) buf.destroy();
        },

        __release_buffer: function(buffer_h) {
            buffers.take(buffer_h);
        },

        // ---- Textures & Samplers ----
        __create_texture: function(device_h, label_ptr, label_len, w, h, d, mips, samples, dim, format, usage) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const desc = {
                size: { width: w >>> 0, height: h >>> 0, depthOrArrayLayers: d >>> 0 },
                mipLevelCount: mips >>> 0,
                sampleCount: samples >>> 0,
                dimension: TEXTURE_DIMS[dim] || "2d",
                format: TEXTURE_FORMATS[format] || "rgba8unorm",
                usage: usage >>> 0,
            };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return textures.insert(device.createTexture(desc));
        },

        __texture_create_view: function(tex_h, format, dim, base_mip, mip_cnt, base_layer, layer_cnt) {
            const tex = textures.get(tex_h);
            if (!tex) return 0;
            if (!format && !dim && !base_mip && !mip_cnt && !base_layer && !layer_cnt) {
                return textureViews.insert(tex.createView());
            }
            const desc = {};
            if (TEXTURE_FORMATS[format]) desc.format = TEXTURE_FORMATS[format];
            if (TEXTURE_VIEW_DIMS[dim]) desc.dimension = TEXTURE_VIEW_DIMS[dim];
            if (base_mip) desc.baseMipLevel = base_mip >>> 0;
            if (mip_cnt) desc.mipLevelCount = mip_cnt >>> 0;
            if (base_layer) desc.baseArrayLayer = base_layer >>> 0;
            if (layer_cnt) desc.arrayLayerCount = layer_cnt >>> 0;
            return textureViews.insert(tex.createView(desc));
        },

        __texture_destroy: function(tex_h) {
            const tex = textures.get(tex_h);
            if (tex) tex.destroy();
        },

        __release_texture: function(tex_h) { textures.take(tex_h); },
        __release_texture_view: function(view_h) { textureViews.take(view_h); },

        __create_sampler: function(device_h, au, av, aw, mag, min, mip, lod_min, lod_max, cmp, max_aniso) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const desc = {
                addressModeU: ADDRESS_MODES[au] || "clamp-to-edge",
                addressModeV: ADDRESS_MODES[av] || "clamp-to-edge",
                addressModeW: ADDRESS_MODES[aw] || "clamp-to-edge",
                magFilter: FILTER_MODES[mag] || "linear",
                minFilter: FILTER_MODES[min] || "linear",
                mipmapFilter: FILTER_MODES[mip] || "nearest",
                lodMinClamp: lod_min,
                lodMaxClamp: lod_max,
                maxAnisotropy: max_aniso || 1,
            };
            if (COMPARE_FUNCS[cmp]) desc.compare = COMPARE_FUNCS[cmp];
            return samplers.insert(device.createSampler(desc));
        },

        __release_sampler: function(s_h) { samplers.take(s_h); },

        // ---- Bind Groups & Pipeline Layouts ----
        __create_bind_group_layout: function(device_h, label_ptr, label_len, entries_ptr, entries_cnt) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const dv = new DataView(instance.memory.buffer);
            const entries = [];
            for (let i = 0; i < entries_cnt; i++) {
                const base = entries_ptr + i * 48;
                const binding    = dv.getUint32(base + 0, true);
                const visibility = dv.getUint32(base + 4, true);
                const kind       = dv.getUint32(base + 8, true);
                const entry = { binding, visibility };
                if (kind === 1) {
                    entry.buffer = {
                        type: BUF_BIND_TYPES[dv.getUint32(base + 12, true)] || "uniform",
                        hasDynamicOffset: dv.getUint32(base + 16, true) !== 0,
                        minBindingSize: Number(dv.getBigUint64(base + 24, true)),
                    };
                } else if (kind === 2) {
                    entry.sampler = {
                        type: SAMP_BIND_TYPES[dv.getUint32(base + 20, true)] || "filtering",
                    };
                } else if (kind === 3) {
                    entry.texture = {
                        sampleType: TEX_SAMPLE_TYPES[dv.getUint32(base + 32, true)] || "float",
                        viewDimension: TEXTURE_VIEW_DIMS[dv.getUint32(base + 36, true)] || "2d",
                        multisampled: dv.getUint32(base + 40, true) !== 0,
                    };
                }
                entries.push(entry);
            }
            const desc = { entries };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return bindGroupLayouts.insert(device.createBindGroupLayout(desc));
        },

        __release_bind_group_layout: function(h) { bindGroupLayouts.take(h); },

        __create_bind_group: function(device_h, label_ptr, label_len, layout_h, entries_ptr, entries_cnt) {
            const device = devices.get(device_h);
            const layout = bindGroupLayouts.get(layout_h);
            if (!device || !layout) return 0;
            const dv = new DataView(instance.memory.buffer);
            const entries = [];
            for (let i = 0; i < entries_cnt; i++) {
                const base    = entries_ptr + i * 32;
                const binding = dv.getUint32(base + 0, true);
                const kind    = dv.getUint32(base + 4, true);
                const handle  = dv.getUint32(base + 8, true);
                const offset  = dv.getBigUint64(base + 16, true);
                const size    = dv.getBigUint64(base + 24, true);
                let resource = null;
                if (kind === 1) {
                    resource = { buffer: buffers.get(handle), offset: Number(offset) };
                    if (size !== WHOLE_SIZE) resource.size = Number(size);
                } else if (kind === 2) {
                    resource = samplers.get(handle);
                } else if (kind === 3) {
                    resource = textureViews.get(handle);
                }
                entries.push({ binding, resource });
            }
            const desc = { layout, entries };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return bindGroups.insert(device.createBindGroup(desc));
        },

        __release_bind_group: function(h) { bindGroups.take(h); },

        __create_pipeline_layout: function(device_h, label_ptr, label_len, layouts_ptr, layouts_cnt) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const dv = new DataView(instance.memory.buffer);
            const bgls = [];
            for (let i = 0; i < layouts_cnt; i++) {
                bgls.push(bindGroupLayouts.get(dv.getUint32(layouts_ptr + i * 4, true)));
            }
            const desc = { bindGroupLayouts: bgls };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return pipelineLayouts.insert(device.createPipelineLayout(desc));
        },

        __release_pipeline_layout: function(h) { pipelineLayouts.take(h); },

        // ---- Pipelines ----
        __create_compute_pipeline: function(device_h, label_ptr, label_len, layout_h, mod_h, entry_ptr, entry_len) {
            const device = devices.get(device_h);
            const mod = shaders.get(mod_h);
            if (!device || !mod) return 0;
            const desc = {
                layout: layout_h ? pipelineLayouts.get(layout_h) : "auto",
                compute: {
                    module: mod,
                    entryPoint: readStr(entry_ptr, entry_len),
                },
            };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;
            return computePipelines.insert(device.createComputePipeline(desc));
        },

        __compute_pipeline_get_bind_group_layout: function(pipe_h, group_idx) {
            const pipe = computePipelines.get(pipe_h);
            if (!pipe) return 0;
            return bindGroupLayouts.insert(pipe.getBindGroupLayout(group_idx >>> 0));
        },

        __release_compute_pipeline: function(h) { computePipelines.take(h); },

        __create_render_pipeline: function(
            device_h, label_ptr, label_len, desc_ptr,
            vs_ptr, vs_len, fs_ptr, fs_len,
            vb_ptr, vb_cnt, attr_ptr, attr_cnt, tgt_ptr, tgt_cnt
        ) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const dv = new DataView(instance.memory.buffer);

            const layout_h        = dv.getUint32(desc_ptr + 0, true);
            const vertex_mod_h    = dv.getUint32(desc_ptr + 4, true);
            const fragment_mod_h  = dv.getUint32(desc_ptr + 8, true);
            const topology        = dv.getUint32(desc_ptr + 12, true);
            const front_face      = dv.getUint32(desc_ptr + 16, true);
            const cull_mode       = dv.getUint32(desc_ptr + 20, true);
            const sample_count    = dv.getUint32(desc_ptr + 24, true);
            const depth_enabled   = dv.getUint32(desc_ptr + 28, true);
            const depth_format    = dv.getUint32(desc_ptr + 32, true);
            const depth_write     = dv.getUint32(desc_ptr + 36, true);
            const depth_compare   = dv.getUint32(desc_ptr + 40, true);

            const allAttrs = [];
            for (let i = 0; i < attr_cnt; i++) {
                const base = attr_ptr + i * 16;
                allAttrs.push({
                    format: VERTEX_FORMATS[dv.getUint32(base + 0, true)] || "float32x3",
                    shaderLocation: dv.getUint32(base + 4, true),
                    offset: Number(dv.getBigUint64(base + 8, true)),
                });
            }

            const vbLayouts = [];
            for (let i = 0; i < vb_cnt; i++) {
                const base       = vb_ptr + i * 24;
                const stride     = Number(dv.getBigUint64(base + 0, true));
                const stepMode   = STEP_MODES[dv.getUint32(base + 8, true)] || "vertex";
                const attrStart  = dv.getUint32(base + 12, true);
                const attrCount  = dv.getUint32(base + 16, true);
                vbLayouts.push({
                    arrayStride: stride,
                    stepMode: stepMode,
                    attributes: allAttrs.slice(attrStart, attrStart + attrCount),
                });
            }

            const targets = [];
            for (let i = 0; i < tgt_cnt; i++) {
                const base = tgt_ptr + i * 40;
                const t = {
                    format: TEXTURE_FORMATS[dv.getUint32(base + 0, true)] || "bgra8unorm",
                    writeMask: dv.getUint32(base + 4, true),
                };
                if (dv.getUint32(base + 8, true) !== 0) {
                    t.blend = {
                        color: {
                            operation: BLEND_OPS[dv.getUint32(base + 12, true)] || "add",
                            srcFactor: BLEND_FACTORS[dv.getUint32(base + 16, true)] || "one",
                            dstFactor: BLEND_FACTORS[dv.getUint32(base + 20, true)] || "zero",
                        },
                        alpha: {
                            operation: BLEND_OPS[dv.getUint32(base + 24, true)] || "add",
                            srcFactor: BLEND_FACTORS[dv.getUint32(base + 28, true)] || "one",
                            dstFactor: BLEND_FACTORS[dv.getUint32(base + 32, true)] || "zero",
                        },
                    };
                }
                targets.push(t);
            }

            const desc = {
                layout: layout_h ? pipelineLayouts.get(layout_h) : "auto",
                vertex: {
                    module: shaders.get(vertex_mod_h),
                    entryPoint: readStr(vs_ptr, vs_len),
                    buffers: vbLayouts,
                },
                primitive: {
                    topology: TOPOLOGIES[topology] || "triangle-list",
                    frontFace: FRONT_FACES[front_face] || "ccw",
                    cullMode: CULL_MODES[cull_mode] || "none",
                },
                multisample: {
                    count: sample_count || 1,
                },
            };

            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;

            if (fragment_mod_h) {
                desc.fragment = {
                    module: shaders.get(fragment_mod_h),
                    entryPoint: readStr(fs_ptr, fs_len),
                    targets: targets,
                };
            }

            if (depth_enabled) {
                desc.depthStencil = {
                    format: TEXTURE_FORMATS[depth_format] || "depth24plus",
                    depthWriteEnabled: depth_write !== 0,
                    depthCompare: COMPARE_FUNCS[depth_compare] || "less",
                };
            }

            return renderPipelines.insert(device.createRenderPipeline(desc));
        },

        __render_pipeline_get_bind_group_layout: function(pipe_h, group_idx) {
            const pipe = renderPipelines.get(pipe_h);
            if (!pipe) return 0;
            return bindGroupLayouts.insert(pipe.getBindGroupLayout(group_idx >>> 0));
        },

        __release_render_pipeline: function(h) { renderPipelines.take(h); },

        // ---- Queue Operations ----
        __queue_write_buffer: function(queue_h, buf_h, offset, data_ptr, data_len) {
            const queue = queues.get(queue_h);
            const buf = buffers.get(buf_h);
            if (!queue || !buf || data_len <= 0) return;
            const bytes = new Uint8Array(instance.memory.buffer, data_ptr, data_len);
            queue.writeBuffer(buf, Number(offset), bytes);
        },

        __queue_write_texture: function(queue_h, tex_h, mip, ox, oy, oz, w, h, d, bpr, rpi, data_ptr, data_len) {
            const queue = queues.get(queue_h);
            const tex = textures.get(tex_h);
            if (!queue || !tex || data_len <= 0) return;
            const bytes = new Uint8Array(instance.memory.buffer, data_ptr, data_len);
            queue.writeTexture(
                { texture: tex, mipLevel: mip >>> 0, origin: { x: ox >>> 0, y: oy >>> 0, z: oz >>> 0 } },
                bytes,
                { bytesPerRow: bpr >>> 0, rowsPerImage: (rpi || h) >>> 0 },
                { width: w >>> 0, height: h >>> 0, depthOrArrayLayers: d >>> 0 }
            );
        },

        __queue_submit: function(queue_h, cmds_ptr, cmds_cnt) {
            const queue = queues.get(queue_h);
            if (!queue || cmds_cnt <= 0) return;
            const dv = new DataView(instance.memory.buffer);
            const cmds = [];
            for (let i = 0; i < cmds_cnt; i++) {
                const c = commandBuffers.get(dv.getUint32(cmds_ptr + i * 4, true));
                if (c) cmds.push(c);
            }
            queue.submit(cmds);
        },

        // ---- Command Encoder ----
        __create_command_encoder: function(device_h, label_ptr, label_len) {
            const device = devices.get(device_h);
            if (!device) return 0;
            const label = readStr(label_ptr, label_len);
            return commandEncoders.insert(device.createCommandEncoder(label ? { label } : {}));
        },

        __command_encoder_copy_buffer_to_buffer: function(enc_h, src_h, src_off, dst_h, dst_off, size) {
            const enc = commandEncoders.get(enc_h);
            const src = buffers.get(src_h);
            const dst = buffers.get(dst_h);
            if (enc && src && dst) {
                enc.copyBufferToBuffer(src, Number(src_off), dst, Number(dst_off), Number(size));
            }
        },

        __command_encoder_copy_texture_to_buffer: function(enc_h, tex_h, mip, ox, oy, oz, buf_h, buf_off, bpr, rpi, w, h, d) {
            const enc = commandEncoders.get(enc_h);
            const tex = textures.get(tex_h);
            const buf = buffers.get(buf_h);
            if (enc && tex && buf) {
                enc.copyTextureToBuffer(
                    { texture: tex, mipLevel: mip >>> 0, origin: { x: ox >>> 0, y: oy >>> 0, z: oz >>> 0 } },
                    { buffer: buf, offset: Number(buf_off), bytesPerRow: bpr >>> 0, rowsPerImage: (rpi || h) >>> 0 },
                    { width: w >>> 0, height: h >>> 0, depthOrArrayLayers: d >>> 0 }
                );
            }
        },

        __command_encoder_copy_buffer_to_texture: function(enc_h, buf_h, buf_off, bpr, rpi, tex_h, mip, ox, oy, oz, w, h, d) {
            const enc = commandEncoders.get(enc_h);
            const buf = buffers.get(buf_h);
            const tex = textures.get(tex_h);
            if (enc && buf && tex) {
                enc.copyBufferToTexture(
                    { buffer: buf, offset: Number(buf_off), bytesPerRow: bpr >>> 0, rowsPerImage: (rpi || h) >>> 0 },
                    { texture: tex, mipLevel: mip >>> 0, origin: { x: ox >>> 0, y: oy >>> 0, z: oz >>> 0 } },
                    { width: w >>> 0, height: h >>> 0, depthOrArrayLayers: d >>> 0 }
                );
            }
        },

        __command_encoder_begin_compute_pass: function(enc_h, label_ptr, label_len) {
            const enc = commandEncoders.get(enc_h);
            if (!enc) return 0;
            const label = readStr(label_ptr, label_len);
            return computePasses.insert(enc.beginComputePass(label ? { label } : {}));
        },

        __command_encoder_begin_render_pass: function(enc_h, label_ptr, label_len, colors_ptr, colors_cnt, depth_ptr) {
            const enc = commandEncoders.get(enc_h);
            if (!enc) return 0;
            const dv = new DataView(instance.memory.buffer);
            const colorAttachments = [];
            for (let i = 0; i < colors_cnt; i++) {
                const base = colors_ptr + i * 48;
                const att = {
                    view: textureViews.get(dv.getUint32(base + 0, true)),
                    loadOp: LOAD_OPS[dv.getUint32(base + 8, true)] || "clear",
                    storeOp: STORE_OPS[dv.getUint32(base + 12, true)] || "store",
                    clearValue: {
                        r: dv.getFloat64(base + 16, true),
                        g: dv.getFloat64(base + 24, true),
                        b: dv.getFloat64(base + 32, true),
                        a: dv.getFloat64(base + 40, true),
                    },
                };
                const resolve_h = dv.getUint32(base + 4, true);
                if (resolve_h) att.resolveTarget = textureViews.get(resolve_h);
                colorAttachments.push(att);
            }
            const desc = { colorAttachments };
            const label = readStr(label_ptr, label_len);
            if (label) desc.label = label;

            if (depth_ptr && dv.getUint32(depth_ptr + 0, true) !== 0) {
                desc.depthStencilAttachment = {
                    view: textureViews.get(dv.getUint32(depth_ptr + 4, true)),
                    depthLoadOp: LOAD_OPS[dv.getUint32(depth_ptr + 8, true)] || "clear",
                    depthStoreOp: STORE_OPS[dv.getUint32(depth_ptr + 12, true)] || "store",
                    depthClearValue: dv.getFloat32(depth_ptr + 16, true),
                    depthReadOnly: dv.getUint32(depth_ptr + 20, true) !== 0,
                };
            }
            return renderPasses.insert(enc.beginRenderPass(desc));
        },

        __command_encoder_finish: function(enc_h, label_ptr, label_len) {
            const enc = commandEncoders.get(enc_h);
            if (!enc) return 0;
            const label = readStr(label_ptr, label_len);
            return commandBuffers.insert(enc.finish(label ? { label } : {}));
        },

        __release_command_encoder: function(h) { commandEncoders.take(h); },
        __release_command_buffer: function(h) { commandBuffers.take(h); },

        // ---- Compute Pass ----
        __compute_pass_set_pipeline: function(pass_h, pipe_h) {
            const pass = computePasses.get(pass_h);
            const pipe = computePipelines.get(pipe_h);
            if (pass && pipe) pass.setPipeline(pipe);
        },

        __compute_pass_set_bind_group: function(pass_h, index, bg_h, dyn_ptr, dyn_cnt) {
            const pass = computePasses.get(pass_h);
            const bg = bindGroups.get(bg_h);
            if (!pass || !bg) return;
            if (dyn_cnt > 0) {
                const offs = new Uint32Array(instance.memory.buffer, dyn_ptr, dyn_cnt);
                pass.setBindGroup(index >>> 0, bg, offs);
            } else {
                pass.setBindGroup(index >>> 0, bg);
            }
        },

        __compute_pass_dispatch_workgroups: function(pass_h, x, y, z) {
            const pass = computePasses.get(pass_h);
            if (pass) pass.dispatchWorkgroups(x >>> 0, y >>> 0, z >>> 0);
        },

        __compute_pass_end: function(pass_h) {
            const pass = computePasses.get(pass_h);
            if (pass) pass.end();
        },

        __release_compute_pass: function(h) { computePasses.take(h); },

        // ---- Render Pass ----
        __render_pass_set_pipeline: function(pass_h, pipe_h) {
            const pass = renderPasses.get(pass_h);
            const pipe = renderPipelines.get(pipe_h);
            if (pass && pipe) pass.setPipeline(pipe);
        },

        __render_pass_set_bind_group: function(pass_h, index, bg_h, dyn_ptr, dyn_cnt) {
            const pass = renderPasses.get(pass_h);
            const bg = bindGroups.get(bg_h);
            if (!pass || !bg) return;
            if (dyn_cnt > 0) {
                const offs = new Uint32Array(instance.memory.buffer, dyn_ptr, dyn_cnt);
                pass.setBindGroup(index >>> 0, bg, offs);
            } else {
                pass.setBindGroup(index >>> 0, bg);
            }
        },

        __render_pass_set_vertex_buffer: function(pass_h, slot, buf_h, offset, size) {
            const pass = renderPasses.get(pass_h);
            const buf = buffers.get(buf_h);
            if (pass && buf) {
                const sizeArg = (size === WHOLE_SIZE) ? undefined : Number(size);
                pass.setVertexBuffer(slot >>> 0, buf, Number(offset), sizeArg);
            }
        },

        __render_pass_set_index_buffer: function(pass_h, buf_h, format, offset, size) {
            const pass = renderPasses.get(pass_h);
            const buf = buffers.get(buf_h);
            if (pass && buf) {
                const sizeArg = (size === WHOLE_SIZE) ? undefined : Number(size);
                pass.setIndexBuffer(buf, INDEX_FORMATS[format] || "uint32", Number(offset), sizeArg);
            }
        },

        __render_pass_set_viewport: function(pass_h, x, y, w, h, min_d, max_d) {
            const pass = renderPasses.get(pass_h);
            if (pass) pass.setViewport(x, y, w, h, min_d, max_d);
        },

        __render_pass_set_scissor_rect: function(pass_h, x, y, w, h) {
            const pass = renderPasses.get(pass_h);
            if (pass) pass.setScissorRect(x >>> 0, y >>> 0, w >>> 0, h >>> 0);
        },

        __render_pass_draw: function(pass_h, vc, ic, fv, fi) {
            const pass = renderPasses.get(pass_h);
            if (pass) pass.draw(vc >>> 0, ic >>> 0, fv >>> 0, fi >>> 0);
        },

        __render_pass_draw_indexed: function(pass_h, ic, inst_c, fi, bv, f_inst) {
            const pass = renderPasses.get(pass_h);
            if (pass) pass.drawIndexed(ic >>> 0, inst_c >>> 0, fi >>> 0, bv | 0, f_inst >>> 0);
        },

        __render_pass_end: function(pass_h) {
            const pass = renderPasses.get(pass_h);
            if (pass) pass.end();
        },

        __release_render_pass: function(h) { renderPasses.take(h); },

        // ---- Frame Loop Helper ----
        __request_animation_frame: function(cb_id) {
            if (typeof requestAnimationFrame === "function") {
                requestAnimationFrame(() => dispatchCallback(cb_id, 0, 0));
            } else {
                setTimeout(() => dispatchCallback(cb_id, 0, 0), 16);
            }
        },
    };
});
