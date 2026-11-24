/* Exercise the real prefill dispatch with a recording Level Zero driver. */
#define zeKernelCreate test_zeKernelCreate
#define zeKernelSetGroupSize test_zeKernelSetGroupSize
#define zeKernelSetArgumentValue test_zeKernelSetArgumentValue
#define zeCommandListAppendLaunchKernel test_zeCommandListAppendLaunchKernel
#define zeCommandListHostSynchronize test_zeCommandListHostSynchronize
#define zeCommandListAppendMemoryCopy test_zeCommandListAppendMemoryCopy
#define zeCommandListAppendLaunchKernelIndirect test_zeCommandListAppendLaunchKernelIndirect
#define zeCommandListAppendBarrier test_zeCommandListAppendBarrier
#define XE_TEST_PREFILL_TILE
static int xe_test_prefill_tile_rows;
#include "../xenolith.c"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>

typedef struct {
    uint64_t arguments[17];
} test_kernel;

static test_kernel causal_kernel, visual_kernel, global_kernel;
static test_kernel f16_dense_slm, f16_shared_gate_up_2d;
static int batch_slm;
static test_kernel generic_kernel, input_kernel, finish_kernel;
static test_kernel f16_dense, f16_dense_m512, f16_dense_tail, f16_grouped, f16_args, f16_gate_up, f16_routed_gate_up, f16_expert_tiles, f16_down;
static const xe_layer *batch_layers;
static unsigned shared_launches, routed_launches, gate_tile_launches;
static int batch_fused;
static unsigned route_passes, route_barriers, route_arg_launches;
static unsigned f16_dense_launches, f16_grouped_launches;
static test_kernel stage_kernels[3];
static unsigned stage_operations;
static ze_group_count_t stage_grids[3];
static int testing_stages;
static ze_kernel_handle_t last_kernel;
static unsigned creates, group_sizes, launches;
static xe_prefill_workspace *active_workspace;
static int batch_rows;
static xe_attention_mode batch_mode;
static unsigned attention_count, input_count, finish_count, copy_count;

static void batch_launch(test_kernel *kernel, const ze_group_count_t *groups) {
    if (!active_workspace) return;
    xe_prefill_workspace *w = active_workspace;
    unsigned tiles = (batch_rows + 511) / 512;
    unsigned layer = finish_count / tiles;
    int start = (finish_count % tiles) * 512;
    int rows = batch_rows - start;
    if (rows > 512) rows = 512;
    if (kernel == &causal_kernel || kernel == &visual_kernel || kernel == &global_kernel) {
        assert(attention_count < XE_LAYERS);
        assert(finish_count == attention_count * tiles);
        test_kernel *expected = XE_IS_GLOBAL(attention_count) ? &global_kernel
                              : batch_mode == XE_ATTENTION_VISUAL ? &visual_kernel
                              : &causal_kernel;
        assert(kernel == expected && kernel->arguments[4] == (unsigned)batch_rows);
        attention_count++;
    } else if (kernel == &input_kernel) {
        assert(layer < XE_LAYERS && attention_count == layer + 1);
        assert(input_count == finish_count);
        assert(kernel->arguments[0] == (uintptr_t)(w->attention_output + (size_t)start * XE_EMBD));
        assert(kernel->arguments[5] == (uintptr_t)w->dense_input.qs);
        assert(kernel->arguments[8] == (uintptr_t)w->moe_input.qs);
        assert(kernel->arguments[11] == (uintptr_t)w->router_input);
        assert(kernel->arguments[13] == (unsigned)rows && rows <= w->ffn_capacity);
        assert(kernel->arguments[15] == (uintptr_t)w->dense_input.hf);
        assert(kernel->arguments[16] == (uintptr_t)w->moe_input.hf);
        input_count++;
    } else if (kernel == &f16_dense || kernel == &f16_dense_m512 || kernel == &f16_dense_tail || kernel == &f16_dense_slm) {
        unsigned m = kernel->arguments[4], n = kernel->arguments[5];
        test_kernel *tiled = m % 32 ? &f16_dense_tail : &f16_dense_m512;
        assert(kernel->arguments[2]);
        if (batch_slm && m >= 64 && n % 32 == 0) {
            assert(kernel == &f16_dense_slm);
            assert(groups->groupCountX == (m + 63) / 64 && groups->groupCountY == n / 32);
        } else {
            assert(kernel == (n % 64 ? &f16_dense : tiled));
            assert(groups->groupCountX == (m + 31) / 32);
            assert(groups->groupCountY == (n % 64 ? (n + 15) / 16 : n / 64));
        }
        f16_dense_launches++;
    } else if (kernel == &f16_gate_up || kernel == &f16_shared_gate_up_2d) {
        const xe_layer *weights = &batch_layers[layer];
        const uint64_t *args = kernel->arguments;
        assert(groups->groupCountY == XE_DENSE_FFN / 64 && groups->groupCountZ == 1);
        if (kernel == &f16_shared_gate_up_2d) {
            assert(groups->groupCountX == (unsigned)(rows + 63) / 64);
            assert(args[6] == (unsigned)rows && args[7] == XE_DENSE_FFN);
        } else {
            assert(rows == 512 && groups->groupCountX == 16);
            assert(!args[6] && !args[7] && args[8] == XE_DENSE_FFN && !args[9]);
        }
        assert(args[0] == (uintptr_t)weights->ffn_gate.qs && args[1] == (uintptr_t)weights->ffn_gate.d);
        assert(args[2] == (uintptr_t)weights->ffn_up.qs && args[3] == (uintptr_t)weights->ffn_up.d);
        assert(args[4] == (uintptr_t)w->dense_input.hf && args[5] == (uintptr_t)w->dense_activation.hf);
        shared_launches++;
    } else if (kernel == &f16_expert_tiles) {
        const uint64_t *args = kernel->arguments;
        assert(groups->groupCountX == 1 && groups->groupCountY == 1);
        assert(args[0] == (uintptr_t)w->routes.expert_count && args[1] == (uintptr_t)w->routes.token_offset);
        assert(args[2] == (uintptr_t)w->routes.expert_tiles && args[3] == (uintptr_t)w->routes.expert_grids);
        assert(route_barriers == 2 * route_arg_launches + gate_tile_launches);
        gate_tile_launches++;
    } else if (kernel == &f16_args) {
        assert(kernel->arguments[0] == (uintptr_t)w->routes.tile_expert);
        assert(kernel->arguments[1] == (uintptr_t)w->routes.f16_groups);
        assert(kernel->arguments[2] == (unsigned)(rows >= 32 && rows <= 96 ? 16 : 0));
        assert(route_barriers == route_arg_launches * 2 + gate_tile_launches + 1);
        route_arg_launches++;
        route_passes = 0;
    } else if (kernel == &finish_kernel) {
        assert(input_count == finish_count + 1);
        float *output = w->hidden[(layer + 1) % 2] + (size_t)start * XE_EMBD;
        assert(kernel->arguments[0] == (uintptr_t)w->dense_down);
        assert(kernel->arguments[1] == (uintptr_t)w->moe_output);
        assert(kernel->arguments[5] == (uintptr_t)(w->attention_output + (size_t)start * XE_EMBD));
        assert(kernel->arguments[7] == (uintptr_t)output);
        assert(kernel->arguments[8] == (unsigned)rows && groups->groupCountX == (unsigned)rows);
        /* Marker writes exercise the real tile output offsets and hidden swap.
         * They do not simulate attention, quantization or GPU synchronization. */
        for (int row = 0; row < rows; row++) {
            float marker = (float)(layer * 2048 + start + row);
            output[(size_t)row * XE_EMBD] = marker;
            output[(size_t)(row + 1) * XE_EMBD - 1] = marker;
        }
        finish_count++;
    }
}

ze_result_t ZE_APICALL test_zeKernelCreate(ze_module_handle_t module,
        const ze_kernel_desc_t *desc, ze_kernel_handle_t *out) {
    assert(module);
    assert(desc->stype == ZE_STRUCTURE_TYPE_KERNEL_DESC);
    assert(!strcmp(desc->pKernelName, "xe_prefill_attn_online_b8_swa_visual"));
    *out = (ze_kernel_handle_t)&visual_kernel;
    creates++;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeKernelSetGroupSize(ze_kernel_handle_t kernel,
        uint32_t x, uint32_t y, uint32_t z) {
    assert(kernel == (ze_kernel_handle_t)&visual_kernel);
    assert(x == 128 && y == 1 && z == 1);
    group_sizes++;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeKernelSetArgumentValue(ze_kernel_handle_t kernel,
        uint32_t index, size_t size, const void *value) {
    test_kernel *record = (test_kernel *)kernel;
    assert(record && index < sizeof record->arguments / sizeof *record->arguments && size <= sizeof record->arguments[index]);
    record->arguments[index] = 0;
    memcpy(&record->arguments[index], value, size);
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeCommandListAppendLaunchKernel(
        ze_command_list_handle_t commands, ze_kernel_handle_t kernel,
        const ze_group_count_t *groups, ze_event_handle_t event,
        uint32_t wait_count, ze_event_handle_t *waits) {
    assert(commands && kernel && groups->groupCountX > 0);
    assert(!event && !wait_count && !waits);
    for (unsigned i = 0; i < 3; i++)
        if (kernel == (ze_kernel_handle_t)&stage_kernels[i]) {
            assert(testing_stages && stage_operations == 2 * i);
            stage_grids[i] = *groups;
            stage_operations++;
            return ZE_RESULT_SUCCESS;
        }
    assert(groups->groupCountY > 0 && groups->groupCountZ == 1);
    last_kernel = kernel;
    launches++;
    batch_launch((test_kernel *)kernel, groups);
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeCommandListAppendLaunchKernelIndirect(
        ze_command_list_handle_t commands, ze_kernel_handle_t kernel,
        const ze_group_count_t *groups, ze_event_handle_t event,
        uint32_t wait_count, ze_event_handle_t *waits) {
    assert(commands && !event && !wait_count && !waits);
    assert(route_barriers == route_arg_launches * 2 + gate_tile_launches);
    xe_prefill_workspace *w = active_workspace;
    if (kernel == (ze_kernel_handle_t)&f16_routed_gate_up) {
        const xe_q4 *weight = &batch_layers[finish_count / ((batch_rows + 511) / 512)].gate_up_exps;
        const uint64_t *args = f16_routed_gate_up.arguments;
        assert(gate_tile_launches == routed_launches + 1);
        assert(groups == &w->routes.expert_grids->gate_up);
        assert(args[0] == (uintptr_t)weight->qs && args[1] == (uintptr_t)weight->d);
        assert(args[2] == (uintptr_t)(weight->qs + XE_EXPERT_FFN * XE_EMBD / 2));
        assert(args[3] == (uintptr_t)(weight->d + XE_EXPERT_FFN * XE_EMBD / 32));
        assert(args[4] == (uintptr_t)w->packed_moe.hf && args[5] == (uintptr_t)w->expert_activation.hf);
        assert(args[6] == (uintptr_t)w->routes.expert_tiles && args[7] == (uintptr_t)w->routes.token_offset);
        assert(args[8] == XE_EXPERT_FFN && args[9] == 2 * XE_EXPERT_FFN);
        routed_launches++;
        return ZE_RESULT_SUCCESS;
    }
    if (kernel == (ze_kernel_handle_t)&f16_down) {
        const xe_q4 *weight = &batch_layers[finish_count / ((batch_rows + 511) / 512)].down_exps;
        const uint64_t *args = f16_down.arguments;
        assert(batch_fused && groups == &w->routes.expert_grids->down);
        assert(args[0] == (uintptr_t)weight->qs && args[1] == (uintptr_t)weight->d);
        assert(args[2] == (uintptr_t)w->expert_activation.hf && args[3] == (uintptr_t)w->expert_down);
        assert(args[4] == (uintptr_t)w->routes.expert_tiles && args[5] == (uintptr_t)w->routes.token_offset);
        f16_grouped_launches++;
        return ZE_RESULT_SUCCESS;
    }
    assert(kernel == (ze_kernel_handle_t)&f16_grouped);
    const uint64_t *args = f16_grouped.arguments;
    int down = args[8] == XE_EMBD;
    int small = f16_args.arguments[2] == 16;
    int pass = small ? 0 : route_passes % 3;
    const int bases[] = {0, 256, 384}, heights[] = {32, 16, 8};
    assert(down == (batch_fused || route_passes >= (small ? 1u : 3u)));
    assert(args[2] == (uintptr_t)(down ? w->expert_activation.hf : w->packed_moe.hf));
    assert(args[6] == (uintptr_t)(w->routes.tile_expert + bases[pass]));
    assert(args[7] == (uintptr_t)(w->routes.tile_m0 + bases[pass]));
    assert(args[10] == (unsigned)(small ? 16 : heights[pass]));
    assert((const void *)groups == (*w->routes.f16_groups)[down][pass]);
    route_passes++;
    f16_grouped_launches++;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeCommandListAppendBarrier(
        ze_command_list_handle_t commands, ze_event_handle_t event,
        uint32_t wait_count, ze_event_handle_t *waits) {
    assert(commands && !event && !wait_count && !waits);
    if (testing_stages) {
        assert(stage_operations == 1 || stage_operations == 3);
        stage_operations++;
    } else {
        route_barriers++;
    }
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeCommandListAppendMemoryCopy(
        ze_command_list_handle_t commands, void *dest, const void *source,
        size_t size, ze_event_handle_t event, uint32_t wait_count,
        ze_event_handle_t *waits) {
    assert(active_workspace && commands && dest && source);
    assert(!event && !wait_count && !waits);
    assert(size == (size_t)batch_rows * XE_GLOBAL_HEAD_DIM * sizeof(_Float16));
    copy_count++;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeCommandListHostSynchronize(
        ze_command_list_handle_t commands, uint64_t timeout) {
    assert(commands && timeout == UINT64_MAX);
    return ZE_RESULT_SUCCESS;
}

static void attention_case(xe_engine *e, xe_attention_mode mode,
                           int dimension, test_kernel *expected) {
    float q = 0, output = 0;
    _Float16 k = 0, v = 0;
    int heads = dimension == 256 ? 8 : 2;
    unsigned before = launches;
    xe_prefill_attention_online_append(e, &q, &k, &v, &output,
                                        17, 24, dimension, heads, 7, 1024, mode);
    assert(launches == before + 1 && last_kernel == (ze_kernel_handle_t)expected);
    assert(expected->arguments[0] == (uintptr_t)&q);
    assert(expected->arguments[1] == (uintptr_t)&k);
    assert(expected->arguments[2] == (uintptr_t)&v);
    assert(expected->arguments[3] == (uintptr_t)&output);
    assert(expected->arguments[4] == 17 && expected->arguments[5] == 24);
    assert(expected->arguments[8] == (unsigned)heads && expected->arguments[9] == 7);
    if (dimension == 256) {
        assert(expected->arguments[6] == 256 && expected->arguments[10] == 1024);
    } else {
        assert(expected->arguments[6] == 17 && expected->arguments[10] == 0);
    }
}

static void span(unsigned char *base, size_t bytes, unsigned char **end,
                  void *ptr, size_t size) {
    unsigned char *p = ptr;
    assert(size && (uintptr_t)p % 64 == 0);
    assert(p >= *end && p + size <= base + bytes);
    p[0] = 0x5a;
    p[size - 1] = 0x5a;
    *end = p + size;
}

static void q8_span(unsigned char *base, size_t bytes, unsigned char **end,
                     xe_q8 *q, int elements) {
    assert(q->n == elements);
    span(base, bytes, end, q->qs, elements);
    span(base, bytes, end, q->d, (size_t)elements / 32 * sizeof *q->d);
    span(base, bytes, end, q->sigma, (size_t)elements / 32 * sizeof *q->sigma);
}

static void layout_case(int rows, size_t expected_bytes) {
    xe_prefill_workspace w;
    size_t bytes = xe_prefill_workspace_layout_rows(&w, NULL, rows, 0);
    assert(bytes == expected_bytes && bytes % 64 == 0);
    unsigned char *memory = aligned_alloc(64, bytes + 128);
    assert(memory);
    memset(memory, 0xa5, 64);
    memset(memory + bytes + 64, 0xa5, 64);
    unsigned char *base = memory + 64, *end = base;
    assert(xe_prefill_workspace_layout_rows(&w, base, rows, 0) == bytes);
    assert(!w.routes.f16_groups && !w.routes.expert_tiles && !w.routes.expert_grids);
    int ffn = rows < 512 ? rows : 512, routes = ffn * 8;
    assert(w.capacity == rows && w.ffn_capacity == ffn);
#define SPAN(member, count) span(base, bytes, &end, w.member, (size_t)(count) * sizeof *w.member)
#define Q8(member, count) q8_span(base, bytes, &end, &w.member, (count))
    SPAN(hidden[0], rows * 2816);
    SPAN(hidden[1], rows * 2816);
    SPAN(row_scale, rows);
    Q8(attention_input, rows * 2816);
    SPAN(q_projection, rows * 8192);
    SPAN(k_projection, rows * 2048);
    SPAN(v_projection, rows * 2048);
    SPAN(rope_swa_cos, rows * 128);
    SPAN(rope_swa_sin, rows * 128);
    SPAN(rope_global_cos, rows * 256);
    SPAN(rope_global_sin, rows * 256);
    SPAN(q_heads, rows * 8192);
    SPAN(k_batch, rows * 2048);
    SPAN(v_batch, rows * 2048);
    SPAN(k_stage, (1023 + rows) * 2048);
    SPAN(v_stage, (1023 + rows) * 2048);
    SPAN(attention_heads, rows * 8192);
    Q8(heads_q8, rows * 8192);
    SPAN(attention_projection, rows * 2816);
    SPAN(attention_output, rows * 2816);
    Q8(dense_input, ffn * 2816);
    Q8(moe_input, ffn * 2816);
    SPAN(router_input, ffn * 2816);
    SPAN(router_logits, ffn * 128);
    SPAN(route_expert, routes);
    SPAN(route_weight, routes);
    SPAN(routes.expert_count, 128);
    SPAN(routes.token_offset, 129);
    SPAN(routes.cursor, 128);
    SPAN(routes.tile_expert, 512);
    SPAN(routes.tile_m0, 512);
    SPAN(routes.packed_route, routes);
    SPAN(routes.route_packed, routes);
    Q8(packed_moe, routes * 2816);
    SPAN(dense_gate, ffn * 2112);
    SPAN(dense_up, ffn * 2112);
    Q8(dense_activation, ffn * 2112);
    SPAN(dense_down, ffn * 2816);
    SPAN(expert_gate_up, routes * 1408);
    Q8(expert_activation, routes * 704);
    SPAN(expert_down, routes * 2816);
    SPAN(moe_output, ffn * 2816);
#undef SPAN
#undef Q8
    assert((size_t)(base + bytes - end) < 64);
    for (int i = 0; i < 64; i++)
        assert(memory[i] == 0xa5 && memory[bytes + 64 + i] == 0xa5);
    free(memory);
}

static void batch_cases(xe_engine *e, int f16, int slm) {
    batch_slm = slm;
    e->gpu.f16_dense_slm = slm ? (ze_kernel_handle_t)&f16_dense_slm : NULL;
    /* These handles record launch arguments; no kernel numerics run here. */
    ze_kernel_handle_t *generic[] = {
        &e->gpu.prefill_rms_scale, &e->gpu.prefill_norm_q8,
        &e->gpu.prefill_q4q8_n32, &e->gpu.prefill_q4q8_n64,
        &e->gpu.prefill_q4q8_n128, &e->gpu.prefill_q4q8_n128_tail,
        &e->gpu.prefill_qkv_post, &e->gpu.prefill_heads_q8,
        &e->gpu.prefill_rms_residual, &e->gpu.prefill_swa_stage,
        &e->gpu.prefill_swa_commit, &e->gpu.prefill_geglu_q8,
        &e->gpu.prefill_router_gemm, &e->gpu.prefill_router_top8,
        &e->gpu.prefill_route_reset, &e->gpu.prefill_route_count,
        &e->gpu.prefill_route_prefix, &e->gpu.prefill_route_scatter,
        &e->gpu.prefill_route_pack, &e->gpu.prefill_q4q8_grouped_n128,
        &e->gpu.prefill_q4q8_grouped_gate_n128, &e->gpu.prefill_q4q8_grouped_down_n128,
        &e->gpu.prefill_q4q8_grouped_m16_n64, &e->gpu.prefill_q4q8_grouped_m16_n128,
        &e->gpu.prefill_q4q8_grouped_m8_n128, &e->gpu.prefill_expert_geglu_q8,
        &e->gpu.prefill_route_reduce
    };
    for (size_t i = 0; i < sizeof generic / sizeof *generic; i++)
        *generic[i] = (ze_kernel_handle_t)&generic_kernel;
    e->gpu.prefill_ffn_input_q8 = (ze_kernel_handle_t)&input_kernel;
    e->gpu.prefill_ffn_finish = (ze_kernel_handle_t)&finish_kernel;
    batch_layers = e->layers;
    if (f16) {
        static uint8_t gate_weights[XE_EXPERT_FFN * XE_EMBD / 2 + 1];
        static uint16_t gate_scales[XE_EXPERT_FFN * XE_EMBD / 32 + 1];
        e->gpu.f16_expert_tiles = (ze_kernel_handle_t)&f16_expert_tiles;
        e->gpu.f16_module = (ze_module_handle_t)(uintptr_t)1;
        e->gpu.f16_dense = (ze_kernel_handle_t)&f16_dense;
        e->gpu.f16_dense_tail = (ze_kernel_handle_t)&f16_dense_tail;
        e->gpu.f16_dense_m512 = (ze_kernel_handle_t)&f16_dense_m512;
        e->gpu.f16_grouped = (ze_kernel_handle_t)&f16_grouped;
        e->gpu.f16_routed_down = (ze_kernel_handle_t)&f16_down;
        e->gpu.f16_args = (ze_kernel_handle_t)&f16_args;
        for (int i = 0; i < XE_LAYERS; i++) {
            xe_layer *layer = &e->layers[i];
            layer->attn_q.blocks = layer->attn_k.blocks = layer->attn_v.blocks = XE_EMBD / 32;
            layer->attn_o.blocks = XE_Q_HEADS *
                (XE_IS_GLOBAL(i) ? XE_GLOBAL_HEAD_DIM : XE_SWA_HEAD_DIM) / 32;
            layer->ffn_gate.blocks = layer->ffn_up.blocks = XE_EMBD / 32;
            layer->ffn_down.blocks = XE_DENSE_FFN / 32;
            layer->ffn_gate.qs = layer->gate_up_exps.qs = gate_weights;
            layer->ffn_gate.d = layer->gate_up_exps.d = gate_scales;
            layer->ffn_up.qs = gate_weights + 1;
            layer->ffn_up.d = gate_scales + 1;
            layer->gate_up_exps.blocks = XE_EMBD / 32;
            layer->down_exps.qs = gate_weights + 2;
            layer->down_exps.d = gate_scales + 2;
            layer->down_exps.blocks = XE_EXPERT_FFN / 32;
        }
    }
    e->context = 4096;
    e->pool_initialized = 1;
    e->owner = pthread_self();
    xe_prefill_workspace w;
    size_t bytes = xe_prefill_workspace_layout_rows(&w, NULL, 1120, f16);
    unsigned char *memory = aligned_alloc(64, bytes + 128);
    assert(memory);
    memset(memory, 0xa5, 64);
    memset(memory + bytes + 64, 0xa5, 64);
    assert(xe_prefill_workspace_layout_rows(&w, memory + 64, 1120, f16) == bytes);
    if (f16) {
        unsigned char *end = memory + 64 + 339131328;
        xe_q8 *planes[] = {&w.attention_input, &w.heads_q8, &w.dense_input, &w.moe_input,
                          &w.packed_moe, &w.dense_activation, &w.expert_activation};
        for (size_t i = 0; i < sizeof planes / sizeof *planes; i++)
            span(memory + 64, bytes, &end, planes[i]->hf, (size_t)planes[i]->n * sizeof(_Float16));
        span(memory + 64, bytes, &end, w.routes.f16_groups, sizeof(*w.routes.f16_groups));
        span(memory + 64, bytes, &end, w.routes.expert_tiles,
             (512 * XE_EXPERTS_USED / 32 + XE_EXPERTS) * sizeof(*w.routes.expert_tiles));
        span(memory + 64, bytes, &end, w.routes.expert_grids, sizeof(*w.routes.expert_grids));
    }
    float *embedding = calloc((size_t)1120 * XE_EMBD, sizeof(float));
    int32_t *tokens = calloc(e->context, sizeof(int32_t));
    float hidden[XE_EMBD];
    assert(embedding && tokens);
    xe_session s = {
        .engine = e, .prefill_capacity = 1120, .prefill_workspace_size = bytes,
        .prefill_workspace = memory + 64, .tokens = tokens, .hidden = hidden,
        /* Recording commands never read/write KV, so share the large arena. */
        .swa_k = (_Float16 *)(memory + 64), .swa_v = (_Float16 *)(memory + 64),
        .global_k = (_Float16 *)(memory + 64), .global_v = (_Float16 *)(memory + 64)
    };
    const struct { int rows, forced_tile, disable_fusion; } cases[] = {
        {511,0,0}, {512,0,0}, {513,0,0}, {1024,0,0}, {1120,0,0},
        {1,0,0}, {31,0,0}, {32,0,0}, {96,0,0}, {97,0,0}, {513,0,1},
        {512,32,0}, {97,16,0}, {15,0,0}, {16,0,0}, {17,0,0}, {63,0,0}, {64,0,0}, {65,0,0}
    };
    for (size_t c = 0; c < sizeof cases / sizeof *cases; c++) {
        batch_rows = cases[c].rows;
        xe_test_prefill_tile_rows = cases[c].forced_tile;
        batch_fused = f16 && !cases[c].disable_fusion;
        int hybrid = batch_fused && e->gpu.f16_dense_block_read;
        e->gpu.f16_shared_gate_up_2d = hybrid ? (ze_kernel_handle_t)&f16_shared_gate_up_2d : NULL;
        e->gpu.f16_gate_up = batch_fused ? (ze_kernel_handle_t)&f16_gate_up : NULL;
        e->gpu.f16_routed_gate_up = batch_fused ? (ze_kernel_handle_t)&f16_routed_gate_up : NULL;
        e->gpu.routed_down_calls = 0;
        shared_launches = routed_launches = gate_tile_launches = 0;
        e->gpu.shared_gate_up_calls = e->gpu.routed_gate_up_calls = 0;
        batch_mode = c % 2 ? XE_ATTENTION_CAUSAL : XE_ATTENTION_VISUAL;
        attention_count = input_count = finish_count = copy_count = 0;
        route_barriers = route_arg_launches = f16_dense_launches = f16_grouped_launches = 0;
        e->gpu.f16_dense_calls = e->gpu.f16_grouped_calls = 0;
        e->gpu.f16_dense_m512_calls = e->gpu.f16_dense_tail_calls = 0;
        e->gpu.f16_dense_slm_calls = 0;
        e->gpu.common_dense_calls = e->gpu.common_grouped_calls = 0;
        s.n_tokens = c % 2 ? 1023 : 0;
        int start = s.n_tokens;
        for (int bank = 0; bank < 2; bank++)
            for (int row = 0; row < 1120; row++) {
                w.hidden[bank][(size_t)row * XE_EMBD] = -1;
                w.hidden[bank][(size_t)(row + 1) * XE_EMBD - 1] = -1;
            }
        active_workspace = &w;
        xe_prefill_batch_append_input(&s, tokens + start, batch_rows, start,
                                     embedding, batch_mode);
        assert(attention_count == XE_LAYERS);
        assert(finish_count == XE_LAYERS * (unsigned)((batch_rows + 511) / 512));
        assert(input_count == finish_count && copy_count == XE_GLOBAL_LAYERS * 4);
        unsigned dense_calls = XE_LAYERS * 4 - XE_GLOBAL_LAYERS + finish_count * 3;
        unsigned shared = batch_fused ? (unsigned)(batch_rows / 512) * XE_LAYERS : 0;
        if (hybrid) shared = finish_count;
        int f16_routes = f16 && !cases[c].forced_tile;
        unsigned routed = batch_fused && f16_routes ? finish_count : 0;
        unsigned grouped_calls = finish_count * 2;
        assert(shared_launches == shared && routed_launches == routed && gate_tile_launches == routed);
        assert(e->gpu.shared_gate_up_calls == shared && e->gpu.routed_gate_up_calls == routed);
        assert(e->gpu.routed_down_calls == routed);
        assert(e->gpu.f16_dense_calls == (f16 ? dense_calls - 2 * shared : 0));
        unsigned full_attention = batch_rows % 32 == 0 ? XE_LAYERS * 4 - XE_GLOBAL_LAYERS : 0;
        unsigned full_ffn = (batch_rows / 512) * XE_LAYERS * (batch_fused ? 1 : 3);
        unsigned tail_projections = hybrid ? 1 : 3;
        if (batch_rows % 512 && batch_rows % 32 == 0) full_ffn += tail_projections * XE_LAYERS;
        assert(e->gpu.f16_dense_slm_calls + e->gpu.f16_dense_tail_calls +
               e->gpu.f16_dense_m512_calls == e->gpu.f16_dense_calls);
        if (slm) {
            full_attention = batch_rows < 64 ? full_attention : 0;
            full_ffn = batch_rows % 512 == 32 ? tail_projections * XE_LAYERS : 0;
        }
        assert(e->gpu.f16_dense_m512_calls == (f16 ? full_attention + full_ffn : 0));
        assert(e->gpu.common_dense_calls == (f16 ? 0 : dense_calls));
        assert(e->gpu.f16_grouped_calls == (f16_routes ? grouped_calls - routed : 0));
        assert(e->gpu.common_grouped_calls == (f16_routes ? 0 : grouped_calls));
        assert(route_arg_launches == (f16_routes ? finish_count : 0));
        assert(route_barriers == route_arg_launches * 2 + routed);
        assert(f16_dense_launches == e->gpu.f16_dense_calls);
        if (routed) assert(f16_grouped_launches == routed);
        else assert(f16_grouped_launches >= e->gpu.f16_grouped_calls);
        assert(s.prefill_pending && s.prefill_pending_rows == batch_rows);
        assert(s.prefill_pending_hidden == w.hidden[XE_LAYERS % 2] +
                                           (size_t)(batch_rows - 1) * XE_EMBD);
        xe_prefill_batch_complete(&s, 0);
        float marker = (float)((XE_LAYERS - 1) * 2048 + batch_rows - 1);
        assert(hidden[0] == marker && hidden[XE_EMBD - 1] == marker);
        assert(!s.prefill_pending && s.n_tokens == start + batch_rows);
        assert(s.prefill_capacity == 1120 && s.prefill_workspace_size == bytes);
        for (int bank = 0; bank < 2; bank++)
            for (int row = batch_rows; row < 1120; row++) {
                assert(w.hidden[bank][(size_t)row * XE_EMBD] == -1);
                assert(w.hidden[bank][(size_t)(row + 1) * XE_EMBD - 1] == -1);
            }
        for (int i = 0; i < 64; i++)
            assert(memory[i] == 0xa5 && memory[bytes + 64 + i] == 0xa5);
        active_workspace = NULL;
        xe_session_reset(&s);
        assert(!s.n_tokens && s.prefill_capacity == 1120);
        assert(s.prefill_workspace == memory + 64 && s.prefill_workspace_size == bytes);
    }
    if (e->gpu.f16_shared_gate_up_2d) {
        assert(!xe_prefill_shared_gate_up_append(e, &e->layers[0], &w, 0));
        assert(!xe_prefill_shared_gate_up_append(e, &e->layers[0], &w, 513));
        w.dense_input.hf++;
        assert(!xe_prefill_shared_gate_up_append(e, &e->layers[0], &w, 511));
        assert(xe_prefill_shared_gate_up_append(e, &e->layers[0], &w, 512));
        assert(last_kernel == (ze_kernel_handle_t)&f16_gate_up);
    }
    xe_test_prefill_tile_rows = 0;
    free(tokens);
    free(embedding);
    free(memory);
}

static void three_stage_cases(xe_engine *e) {
    _Alignas(64) unsigned char buffers[6][64] = {{0}};
    const float *q = (const float *)buffers[0];
    const _Float16 *k = (const _Float16 *)buffers[1];
    const _Float16 *v = (const _Float16 *)buffers[2];
    float *out = (float *)buffers[3];
    xe_three_stage *stage = &e->gpu.three_stage;
    uint64_t no_module = stage->calls[XE_STAGE_NO_MODULE];
    assert(!xe_three_stage_append(e, q, k, v, out, 512, 4096, 8192, 3584,
                                  XE_ATTENTION_CAUSAL));
    assert(stage->calls[XE_STAGE_NO_MODULE] == no_module + 1);

    stage->module = (ze_module_handle_t)(uintptr_t)1;
    stage->score = (float *)buffers[4];
    stage->probability = (float *)buffers[5];
    stage->scratch_bytes = xe_three_stage_scratch_bytes(512, 8192);
    assert(stage->scratch_bytes == 256u * 1024 * 1024);
    for (unsigned i = 0; i < 3; i++)
        stage->kernels[i] = (ze_kernel_handle_t)&stage_kernels[i];

    const struct {
        int rows, keys, capacity, offset;
        xe_three_stage_dispatch expected;
    } cases[] = {
        {512, 4080, 16384, 3568, XE_STAGE_KEYS},
        {16, 4095, 16384, 4079, XE_STAGE_KEYS},
        {16, 4096, 4096, 4080, XE_STAGE_ELIGIBLE},
        {512, 4096, 4096, 3584, XE_STAGE_ELIGIBLE},
        {512, 4112, 16384, 3600, XE_STAGE_ELIGIBLE},
        {16, 8176, 8191, 8160, XE_STAGE_ELIGIBLE},
        {16, 8192, 8193, 8176, XE_STAGE_ELIGIBLE},
        {512, 8192, 16384, 7680, XE_STAGE_ELIGIBLE},
        {512, 8192, 8191, 7680, XE_STAGE_KEYS},
        {16, 8193, 16384, 8177, XE_STAGE_KEYS},
        {512, 8208, 16384, 7696, XE_STAGE_KEYS},
        {16, 4096, 8192, 4081, XE_STAGE_KEYS},
        {15, 4096, 8192, 4081, XE_STAGE_ROWS},
        {32, 4096, 8192, 4064, XE_STAGE_ROWS},
        {513, 8192, 16384, 7679, XE_STAGE_ROWS},
    };
    testing_stages = 1;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        int rows = cases[i].rows, keys = cases[i].keys;
        int capacity = cases[i].capacity, offset = cases[i].offset;
        xe_three_stage_dispatch dispatch = cases[i].expected;
        uint64_t before = stage->calls[dispatch];
        stage_operations = 0;
        assert(xe_three_stage_append(e, q, k, v, out, rows, keys, capacity, offset,
                                     XE_ATTENTION_CAUSAL) == (dispatch == XE_STAGE_ELIGIBLE));
        assert(stage->calls[dispatch] == before + 1);
        if (dispatch != XE_STAGE_ELIGIBLE) {
            assert(!stage_operations);
            continue;
        }
        assert(stage_operations == 5);
        const uint64_t args[][6] = {
            {(uintptr_t)q, (uintptr_t)k, (uintptr_t)stage->score, rows, keys, capacity},
            {(uintptr_t)stage->score, (uintptr_t)stage->probability, rows, keys, offset, 0},
            {(uintptr_t)stage->probability, (uintptr_t)v, (uintptr_t)out, rows, keys, capacity}
        };
        for (unsigned j = 0; j < 3; j++)
            assert(!memcmp(stage_kernels[j].arguments, args[j], sizeof args[j]));
        unsigned tiles = (rows + 63) / 64;
        assert(stage_grids[0].groupCountX == ((unsigned)keys + 127) / 128);
        assert(stage_grids[0].groupCountY == tiles && stage_grids[0].groupCountZ == 16);
        assert(stage_grids[1].groupCountX == (unsigned)rows * 16);
        assert(stage_grids[1].groupCountY == 1 && stage_grids[1].groupCountZ == 1);
        assert(stage_grids[2].groupCountX == 4);
        assert(stage_grids[2].groupCountY == tiles && stage_grids[2].groupCountZ == 16);
    }
    stage_operations = 0;
    assert(!xe_three_stage_append(e, q + 1, k, v, out, 512, 8192, 8192, 7680,
                                  XE_ATTENTION_CAUSAL));
    assert(!xe_three_stage_append(e, q, k, v, out, 512, 8192, 8192, 7680,
                                  XE_ATTENTION_VISUAL));
    stage->scratch_bytes--;
    assert(!xe_three_stage_append(e, q, k, v, out, 512, 8192, 8192, 7680,
                                  XE_ATTENTION_CAUSAL));
    assert(!stage_operations && stage->calls[XE_STAGE_MODE] == 1 &&
           stage->calls[XE_STAGE_ALIGNMENT] == 1 && stage->calls[XE_STAGE_SCRATCH] == 1);
    stage->scratch_bytes++;
    size_t bytes = xe_prefill_workspace_layout_rows(&(xe_prefill_workspace){0}, NULL, 16, 0);
    unsigned char *memory = aligned_alloc(64, bytes);
    assert(memory);
    xe_prefill_workspace w;
    xe_prefill_workspace_layout_rows(&w, memory, 16, 0);
    e->context = 8193;
    size_t cache_elements = (size_t)e->context * XE_GLOBAL_KV_HEADS * XE_GLOBAL_HEAD_DIM;
    _Float16 *cache = aligned_alloc(64, cache_elements * sizeof(*cache));
    assert(cache);
    xe_session session = {.engine = e, .global_k = cache, .global_v = cache};
    batch_rows = 16;
    active_workspace = &w;
    copy_count = 0;
    xe_prefill_attention_batch_append(&session, 5, &w, 16, 8176, XE_ATTENTION_CAUSAL);
    assert(copy_count == 4 && stage_operations == 5);
    assert(stage_kernels[0].arguments[1] == (uintptr_t)cache);
    assert(stage_kernels[0].arguments[4] == 8192 && stage_kernels[0].arguments[5] == 8193);

    test_kernel cow_kernel = {0};
    e->gpu.prefill_attn_online_b8_global_cow = (ze_kernel_handle_t)&cow_kernel;
    session.cow = 1;
    session.cow_split = 8176;
    session.cow_capacity = 16;
    session.cow_global_k[0] = w.k_stage;
    session.cow_global_v[0] = w.v_stage;
    copy_count = stage_operations = 0;
    xe_prefill_attention_batch_append(&session, 5, &w, 16, 8176, XE_ATTENTION_CAUSAL);
    assert(copy_count == 4 && !stage_operations && stage->calls[XE_STAGE_COW] == 1);
    assert(cow_kernel.arguments[1] == (uintptr_t)cache);
    assert(cow_kernel.arguments[3] == (uintptr_t)w.k_stage);
    active_workspace = NULL;
    testing_stages = 0;
    free(cache);
    free(memory);
}

int main(void) {
    xe_engine e = {0};
    e.gpu.module = (ze_module_handle_t)(uintptr_t)1;
    e.gpu.commands = (ze_command_list_handle_t)(uintptr_t)1;
    e.gpu.prefill_attn_online_b8_swa = (ze_kernel_handle_t)&causal_kernel;
    e.gpu.prefill_attn_online_b8_global_shared = (ze_kernel_handle_t)&global_kernel;
    attention_case(&e, XE_ATTENTION_VISUAL, 512, &global_kernel);
    attention_case(&e, XE_ATTENTION_CAUSAL, 256, &causal_kernel);
    assert(creates == 0 && group_sizes == 0);
    attention_case(&e, XE_ATTENTION_VISUAL, 256, &visual_kernel);
    assert(creates == 1 && group_sizes == 1);
    attention_case(&e, XE_ATTENTION_CAUSAL, 256, &causal_kernel);
    attention_case(&e, XE_ATTENTION_VISUAL, 256, &visual_kernel);
    attention_case(&e, XE_ATTENTION_CAUSAL, 512, &global_kernel);
    assert(creates == 1 && group_sizes == 1);
    assert(e.gpu.prefill_attn_online_b8_swa_visual == (ze_kernel_handle_t)&visual_kernel);
    for (size_t i = 0; i < sizeof e.gpu.vision.kernels / sizeof *e.gpu.vision.kernels; i++)
        assert(!e.gpu.vision.kernels[i]);
    puts("Prefill attention dispatch: PASS");
    layout_case(511, 222227840);
    layout_case(512, 222645824);
    layout_case(513, 222837504);
    layout_case(1024, 320738880);
    layout_case(1120, 339131328);
    batch_cases(&e, 0, 0);
    batch_cases(&e, 1, 0);
    batch_cases(&e, 1, 1);
    e.gpu.f16_dense_block_read = 1;
    batch_cases(&e, 1, 1);
    _Alignas(64) uint16_t activation[32];
    assert(xe_f16_block_read_surface(activation, 1 << 24, 1 << 18));
    assert(!xe_f16_block_read_surface(activation + 1, 64, 1));
    assert(!xe_f16_block_read_surface(activation, (1 << 24) + 1, 1));
    assert(!xe_f16_block_read_surface(activation, 64, (1 << 18) + 1));
    puts("Prefill workspace layout and partial batches: PASS");
    three_stage_cases(&e);
    puts("Three-stage prefill guards, capacity stride and launch sequence: PASS");
    return 0;
}
