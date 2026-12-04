/* Run the real allocator against simulated Level Zero driver limits. */
#define zeMemAllocShared test_zeMemAllocShared
#define zeMemFree test_zeMemFree
#define zeDriverGetExtensionProperties test_zeDriverGetExtensionProperties
#define zeDeviceGetModuleProperties test_zeDeviceGetModuleProperties
#define zeDeviceGetComputeProperties test_zeDeviceGetComputeProperties
#define zeDeviceGetProperties test_zeDeviceGetProperties
#define zeModuleDestroy test_zeModuleDestroy
#define zeKernelDestroy test_zeKernelDestroy
#define zeModuleCreate test_zeModuleCreate
#define zeKernelCreate test_zeKernelCreate
#define zeKernelSetGroupSize test_zeKernelSetGroupSize
#define zeKernelGetProperties test_zeKernelGetProperties
#include "../xenolith.c"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <sys/wait.h>

static ze_driver_extension_properties_t extensions[2];
static uint32_t extension_count;
static uint64_t limit;
static ze_result_t allocation_result;
static size_t allocated_size;
static ze_structure_type_t allocated_stype;
static unsigned calls, frees;
static unsigned char storage;

ze_result_t ZE_APICALL test_zeDriverGetExtensionProperties(
    ze_driver_handle_t driver, uint32_t *count, ze_driver_extension_properties_t *out) {
    assert(driver);
    if (out) {
        assert(*count >= extension_count);
        memcpy(out, extensions, extension_count * sizeof(*out));
    }
    *count = extension_count;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeMemAllocShared(
    ze_context_handle_t context, const ze_device_mem_alloc_desc_t *dd,
    const ze_host_mem_alloc_desc_t *hd, size_t size, size_t alignment,
    ze_device_handle_t device, void **out) {
    assert(context && device && alignment == 64 && size % 64 == 0);
    assert(dd->stype == ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
    assert(hd->stype == ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC && hd->pNext == NULL);
    calls++;
    allocated_size = size;
    allocated_stype = 0;
    if (dd->pNext) {
        memcpy(&allocated_stype, dd->pNext, sizeof allocated_stype);
        if (allocated_stype == ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC) {
            const ze_relaxed_allocation_limits_exp_desc_t *relaxed = dd->pNext;
            assert(relaxed->pNext == NULL);
            assert(relaxed->flags == ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE);
#ifdef ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME
        } else if (allocated_stype == ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXT_DESC) {
            const ze_relaxed_allocation_limits_ext_desc_t *relaxed = dd->pNext;
            assert(relaxed->pNext == NULL);
            assert(relaxed->flags == ZE_RELAXED_ALLOCATION_LIMITS_EXT_FLAG_MAX_SIZE);
#endif
        } else {
            assert(0 && "unexpected allocation extension");
        }
    }
    if (size > limit && !dd->pNext) return ZE_RESULT_ERROR_UNSUPPORTED_SIZE;
    if (allocation_result != ZE_RESULT_SUCCESS) return allocation_result;
    *out = &storage;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeMemFree(ze_context_handle_t context, void *p) {
    assert(context && p == &storage);
    frees++;
    return ZE_RESULT_SUCCESS;
}

static ze_device_module_flags_t module_flags = ZE_DEVICE_MODULE_FLAG_FP16;
static int expect_block_read;
static ze_result_t shared_module_result;
static uint32_t dpas_flags, block_flags, subgroup = 16, group_size = 256;
static unsigned module_loads, kernel_loads, modules_destroyed, kernels_destroyed;
static ze_result_t module_result;
#ifdef ZE_DEVICE_COMPUTE_DOTPRODUCT_PROPERTIES_EXT_NAME
static ze_device_compute_dotproduct_ext_properties_t dotproduct;
#endif

ze_result_t ZE_APICALL test_zeDeviceGetModuleProperties(
        ze_device_handle_t device, ze_device_module_properties_t *out) {
    assert(device && out->stype == ZE_STRUCTURE_TYPE_DEVICE_MODULE_PROPERTIES);
    out->flags = module_flags;
    out->fp16flags = ZE_DEVICE_FP_FLAG_DENORM | ZE_DEVICE_FP_FLAG_INF_NAN | ZE_DEVICE_FP_FLAG_ROUND_TO_NEAREST;
    if (out->pNext) {
        xe_intel_device_flags *dp = out->pNext;
        assert(dp->stype == XE_INTEL_MODULE_DP_PROPERTIES);
        dp->flags = dpas_flags;
    }
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeDeviceGetComputeProperties(
        ze_device_handle_t device, ze_device_compute_properties_t *out) {
    assert(device && out->stype == ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES);
    out->maxTotalGroupSize = out->maxGroupSizeX = group_size;
    out->maxGroupCountZ = 16;
    out->maxSharedLocalMemory = 128;
    out->numSubGroupSizes = 1;
    out->subGroupSizes[0] = subgroup;
#ifdef ZE_DEVICE_COMPUTE_DOTPRODUCT_PROPERTIES_EXT_NAME
    if (out->pNext) {
        ze_device_compute_dotproduct_ext_properties_t *dp = out->pNext;
        assert(dp->stype == ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_DOTPRODUCT_EXT_PROPERTIES);
        dp->dp_caps = dotproduct.dp_caps;
        dp->dpas_input_types = dotproduct.dpas_input_types;
        dp->dpas_output_types = dotproduct.dpas_output_types;
    }
#endif
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeDeviceGetProperties(
        ze_device_handle_t device, ze_device_properties_t *out) {
    assert(device && out->stype == ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
    xe_intel_device_flags *block = out->pNext;
    assert(block && block->stype == XE_INTEL_BLOCK_ARRAY_PROPERTIES);
    block->flags = block_flags;
    out->vendorId = 0x8086;
    out->deviceId = 0x64a0; // Lunar Lake, deliberately different from Panther Lake.
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeModuleCreate(
        ze_context_handle_t context, ze_device_handle_t device,
        const ze_module_desc_t *desc, ze_module_handle_t *out,
        ze_module_build_log_handle_t *log) {
    assert(context && device && desc->format == ZE_MODULE_FORMAT_IL_SPIRV && log);
    if (module_loads == 0) {
        assert(desc->pInputModule == (expect_block_read ? _binary_xenolith_f16_2d_spv_start :
                                                          _binary_xenolith_f16_spv_start));
        assert(!*desc->pBuildFlags);
    } else if (desc->pInputModule == _binary_xenolith_shared_gate_up_spv_start) {
        assert(expect_block_read && module_loads == 1 && desc->inputSize > 0 && !*desc->pBuildFlags);
        module_loads++;
        if (shared_module_result == ZE_RESULT_SUCCESS) *out = (ze_module_handle_t)(uintptr_t)3;
        return shared_module_result;
    } else {
        assert(module_loads == 1 && desc->pInputModule == _binary_xenolith_attention_spv_start);
        assert(!strcmp(desc->pBuildFlags, xe_three_stage_build_flags));
    }
    assert(desc->inputSize > 0);
    *out = (ze_module_handle_t)(uintptr_t)++module_loads;
    return module_result;
}

ze_result_t ZE_APICALL test_zeKernelCreate(
        ze_module_handle_t module, const ze_kernel_desc_t *desc, ze_kernel_handle_t *out) {
    if ((uintptr_t)module == 3) {
        assert(!strcmp(desc->pKernelName, "xe_f16_shared_gate_up_2d"));
        *out = (ze_kernel_handle_t)(uintptr_t)14;
        kernel_loads++;
        return ZE_RESULT_SUCCESS;
    }
    const char *names[] = {
        "xe_f16_q4_dense", "xe_f16_q4_dense_m512_half", "xe_f16_q4_dense_tail_half", "xe_f16_q4_descriptors", "xe_f16_descriptor_args",
        "xe_f16_gate_up", "xe_f16_routed_gate_up_half", "xe_f16_expert_tiles", "xe_f16_routed_down_half",
        "xe_f16_q4_dense_slm_half", "qk", "softmax", "pv"
    };
    assert(module && kernel_loads < sizeof names / sizeof *names && !strcmp(desc->pKernelName, names[kernel_loads]));
    *out = (ze_kernel_handle_t)(uintptr_t)++kernel_loads;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeKernelSetGroupSize(
        ze_kernel_handle_t kernel, uint32_t x, uint32_t y, uint32_t z) {
    uint32_t widths[] = {64, 64, 64, 64, 64, 64, 64, 1, 64, 64, 64, 256, 64, 128};
    assert((uintptr_t)kernel >= 1 && (uintptr_t)kernel <= sizeof widths / sizeof *widths);
    assert(x == widths[(uintptr_t)kernel - 1] && y == 1 && z == 1);
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeKernelGetProperties(
        ze_kernel_handle_t kernel, ze_kernel_properties_t *out) {
    assert(kernel && out->stype == ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES);
    out->requiredSubgroupSize = 16;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeModuleDestroy(ze_module_handle_t module) {
    assert(((uintptr_t)module == 2 && kernels_destroyed == 3) ||
           ((uintptr_t)module == 3 && kernels_destroyed == 1));
    modules_destroyed++;
    return ZE_RESULT_SUCCESS;
}

ze_result_t ZE_APICALL test_zeKernelDestroy(ze_kernel_handle_t kernel) {
    assert((uintptr_t)kernel == 11 + kernels_destroyed || (uintptr_t)kernel == 14);
    kernels_destroyed++;
    return ZE_RESULT_SUCCESS;
}

static void extension(uint32_t index, const char *name) {
    snprintf(extensions[index].name, sizeof extensions[index].name, "%s", name);
    extensions[index].version = ZE_MAKE_VERSION(1, 0);
}

static void allocate(xe_engine *e, size_t size, ze_structure_type_t stype) {
    unsigned before = calls, before_free = frees;
    void *p = xe_alloc(e, size, XE_MEM_SHARED);
    assert(p == &storage && calls == before + 1);
    assert(allocated_size == (size + 63) / 64 * 64 && allocated_stype == stype);
    xe_free(e, p, XE_MEM_SHARED);
    assert(frees == before_free + 1);
}

static void failure(xe_engine *e, size_t size, const char *message) {
    int output[2];
    assert(pipe(output) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        close(output[0]);
        assert(dup2(output[1], STDERR_FILENO) >= 0);
        close(output[1]);
        xe_alloc(e, size, XE_MEM_SHARED);
        _exit(0);
    }
    close(output[1]);
    char error[1024];
    size_t length = 0;
    ssize_t n;
    while ((n = read(output[0], error + length, sizeof error - 1 - length)) > 0)
        length += (size_t)n;
    error[length] = 0;
    close(output[0]);
    int status;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 1);
    assert(strstr(error, message));
}

static void prefill_reserve(xe_engine *e) {
    xe_prefill_workspace workspace;
    xe_session source = {
        .engine = e, .prefill_capacity = 512, .n_tokens = 1,
        .swa_spare_k = (_Float16 *)&storage,
        .swa_spare_v = (_Float16 *)&storage
    };
    source.prefill_workspace_size = xe_prefill_workspace_layout_rows(
        &workspace, NULL, source.prefill_capacity, 0);
    source.prefill_workspace = xe_alloc(e, source.prefill_workspace_size,
                                        XE_MEM_SHARED);
    /* Match shadow_new's workspace borrow and transfer of the SWA spares. */
    xe_session shadow = {
        .engine = e, .cow = 1, .prefill_capacity = source.prefill_capacity,
        .prefill_workspace = source.prefill_workspace,
        .prefill_workspace_size = source.prefill_workspace_size
    };
    source.swa_spare_k = source.swa_spare_v = NULL;
    unsigned before = calls, before_free = frees;
    size_t old_size = source.prefill_workspace_size;
    assert(xe_session_prefill_reserve(&source, 512));
    assert(!xe_session_prefill_reserve(&source, 1120));
    assert(!xe_session_prefill_reserve(&shadow, 1120));
    assert(calls == before && frees == before_free);
    assert(source.prefill_capacity == 512 && source.prefill_workspace_size == old_size);
    assert(source.prefill_workspace == shadow.prefill_workspace);

    source.swa_spare_k = (_Float16 *)&storage;
    assert(!xe_session_prefill_reserve(&source, 1120));
    source.swa_spare_v = source.swa_spare_k;
    source.swa_spare_k = NULL;
    assert(!xe_session_prefill_reserve(&source, 1120));
    source.swa_spare_k = source.swa_spare_v;
    source.prefill_pending = 1;
    assert(!xe_session_prefill_reserve(&source, 1120));
    source.prefill_pending = 0;
    assert(!xe_session_prefill_reserve(&source, XE_VISUAL_MAX + 1));
    assert(calls == before && frees == before_free);

    /* Once the borrow ends, growth replaces and frees exactly one block. */
    assert(xe_session_prefill_reserve(&source, 1120));
    assert(calls == before + 1 && frees == before_free + 1);
    assert(source.prefill_capacity == 1120);
    assert(source.prefill_workspace_size == xe_prefill_workspace_layout_rows(
        &workspace, NULL, 1120, 0));
    assert(allocated_size == source.prefill_workspace_size);
    xe_free(e, source.prefill_workspace, XE_MEM_SHARED);
}

static xe_relaxed_limits relaxed_limits(ze_driver_handle_t driver) {
    xe_gpu gpu = {.driver = driver};
    xe_gpu_extensions extensions = {0};
    xe_gpu_read_extensions(&gpu, &extensions);
    return gpu.relaxed_limits;
}

static void prefill_capabilities(ze_driver_handle_t driver) {
    xe_engine e = {.gpu = {
        .driver = driver, .device = (ze_device_handle_t)(uintptr_t)1,
        .context = (ze_context_handle_t)(uintptr_t)1
    }};
    xe_gpu_extensions available = {0};
    ze_device_compute_properties_t compute = {.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES};
    extension_count = 1;
    extension(0, XE_INTEL_MODULE_DP_EXTENSION);
    xe_gpu_read_extensions(&e.gpu, &available);
    assert(available.dpas);
    ze_device_fp_flags_t fp16_flags;
    const char *reason = xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags);
    assert(!strcmp(reason, "dpas"));  // FP16 alone on Xe-LP.
    xe_gpu_init_f16(&e, reason, fp16_flags, 0, &compute);
    assert(!e.gpu.f16_module && !module_loads);
    dpas_flags = XE_INTEL_DP_FLAG_DPAS;
    assert(!strcmp(xe_gpu_f16_unavailable(&e.gpu, &(xe_gpu_extensions){0}, &compute, &fp16_flags), "dpas"));
    module_flags = 0;
    assert(!strcmp(xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags), "fp16"));
    module_flags = ZE_DEVICE_MODULE_FLAG_FP16;
    subgroup = 8;
    assert(!strcmp(xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags), "subgroup-16"));
    subgroup = 16;
    group_size = 32;
    assert(!strcmp(xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags), "workgroup-64"));
    group_size = 64;
#ifdef ZE_DEVICE_COMPUTE_DOTPRODUCT_PROPERTIES_EXT_NAME
    extension_count = 2;
    extension(1, ZE_DEVICE_COMPUTE_DOTPRODUCT_PROPERTIES_EXT_NAME);
    xe_gpu_read_extensions(&e.gpu, &available);
    assert(available.dotproduct);
    dotproduct.dp_caps = ZE_DEVICE_DP_CAPABILITY_FLAG_DEVICE_SYSTOLIC_DPAS_SIMD16 |
                         ZE_DEVICE_DP_CAPABILITY_FLAG_DEVICE_SYSTOLIC_DPAS_DEPTH8 |
                         ZE_DEVICE_DP_CAPABILITY_FLAG_DEVICE_SYSTOLIC_OUTPUT_MATRIX_ROWCOUNT_FIXED8;
    dotproduct.dpas_output_types = ZE_DEVICE_OUTPUT_DATA_TYPE_FLAG_DEVICE_OUTPUT_DATA_FP32;
    assert(!strcmp(xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags), "fp16-dpas"));
    dotproduct.dpas_input_types =
        ZE_DEVICE_INPUT_DATA_TYPE_FLAG_DEVICE_INPUT_DATA_FP16_PACK2_PER_SIMD_LANE;
    assert(!xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags));
    available.dotproduct = 0;
#endif
    reason = xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags);
    assert(!reason);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        module_result = ZE_RESULT_ERROR_MODULE_BUILD_FAILURE;
        xe_gpu_init_f16(&e, reason, fp16_flags, 0, &compute);
        _exit(0);
    }
    int status;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 1);
    const struct {
        uint32_t total, width, slm;
        ze_result_t build;
        int attempted, loaded;
    } shared_cases[] = {
        {64, 64, 32768, ZE_RESULT_SUCCESS, 0, 0},
        {128, 64, 32768, ZE_RESULT_SUCCESS, 0, 0},
        {128, 128, 32767, ZE_RESULT_SUCCESS, 0, 0},
        {128, 128, 32768, ZE_RESULT_SUCCESS, 1, 1},
        {128, 128, 32768, ZE_RESULT_ERROR_MODULE_BUILD_FAILURE, 1, 0}
    };
    for (size_t i = 0; i < sizeof shared_cases / sizeof *shared_cases; i++) {
        pid = fork();
        assert(pid >= 0);
        if (!pid) {
            expect_block_read = 1;
            compute.maxTotalGroupSize = shared_cases[i].total;
            compute.maxGroupSizeX = shared_cases[i].width;
            compute.maxSharedLocalMemory = shared_cases[i].slm;
            shared_module_result = shared_cases[i].build;
            xe_gpu_init_f16(&e, reason, fp16_flags, XE_INTEL_BLOCK_LOAD, &compute);
            assert(e.gpu.f16_dense_slm && e.gpu.f16_gate_up && e.gpu.f16_dense_block_read);
            assert(e.gpu.f16_spv == _binary_xenolith_f16_2d_spv_start);
            assert(module_loads == 1u + shared_cases[i].attempted);
            assert(!!e.gpu.shared_gate_up_module == shared_cases[i].loaded);
            assert(!!e.gpu.f16_shared_gate_up_2d == shared_cases[i].loaded);
            xe_gpu_destroy_module(e.gpu.shared_gate_up_module, &e.gpu.f16_shared_gate_up_2d, 1);
            assert(modules_destroyed == (unsigned)shared_cases[i].loaded);
            _exit(0);
        }
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    xe_gpu_init_f16(&e, reason, fp16_flags, 0, &compute);
    assert(e.gpu.f16_module && e.gpu.f16_dense && e.gpu.f16_grouped && e.gpu.f16_args);
    assert(e.gpu.f16_gate_up && e.gpu.f16_routed_gate_up && e.gpu.f16_expert_tiles && e.gpu.f16_routed_down);
    assert(e.gpu.f16_dense_m512 && e.gpu.f16_dense_tail && e.gpu.f16_dense_slm);
    assert(module_loads == 1 && kernel_loads == 10 && !e.gpu.f16_dense_block_read);
    assert(!xe_f16_native_unpack(fp16_flags & ~ZE_DEVICE_FP_FLAG_DENORM));
    assert(!xe_f16_native_unpack(fp16_flags & ~ZE_DEVICE_FP_FLAG_INF_NAN));
    assert(!xe_f16_native_unpack(fp16_flags & ~ZE_DEVICE_FP_FLAG_ROUND_TO_NEAREST));

    e.context = 8192;
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(!e.gpu.three_stage.module && module_loads == 1);
    group_size = 256;
    assert(!xe_gpu_f16_unavailable(&e.gpu, &available, &compute, &fp16_flags));
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(!e.gpu.three_stage.module && module_loads == 1);
    extension(1, XE_INTEL_BLOCK_ARRAY_EXTENSION);
    extension_count = 2;
    xe_gpu_read_extensions(&e.gpu, &available);
    assert(available.block_array);
    block_flags = XE_INTEL_BLOCK_LOAD;
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(!e.gpu.three_stage.module && module_loads == 1);
    block_flags |= XE_INTEL_BLOCK_STORE;
    e.context = 4095;
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(!e.gpu.three_stage.module && module_loads == 1);
    e.context = 8192;
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(!e.gpu.three_stage.module && module_loads == 1);
    unsigned before = calls, before_free = frees;
    e.gpu.max_mem_alloc_size = limit = 256u * 1024 * 1024;
    xe_three_stage_init(&e, xe_gpu_block_array_flags(&e.gpu, &available), &compute, NULL);
    assert(e.gpu.three_stage.module && module_loads == 2 && kernel_loads == 13);
    assert(calls == before + 2 && allocated_size == limit);
    assert(e.gpu.three_stage.scratch_bytes == limit);
    xe_three_stage_destroy(&e);
    assert(frees == before_free + 2 && modules_destroyed == 1 && kernels_destroyed == 3);
}

int main(void) {
    const size_t gib = (size_t)1024 * 1024 * 1024, cache = 5 * gib / 2;
    ze_driver_handle_t driver = (ze_driver_handle_t)(uintptr_t)1;
    assert(relaxed_limits(driver) == XE_RELAXED_NONE);
    extension_count = 1;
    extension(0, "unrelated_extension");
    assert(relaxed_limits(driver) == XE_RELAXED_NONE);
    extension(0, ZE_RELAXED_ALLOCATION_LIMITS_EXP_NAME);
    assert(relaxed_limits(driver) == XE_RELAXED_EXP);
    extensions[0].version = 0;
    assert(relaxed_limits(driver) == XE_RELAXED_NONE);
#ifdef ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME
    extension(0, ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME);
    assert(relaxed_limits(driver) == XE_RELAXED_EXT);
    extension_count = 2;
    extension(0, ZE_RELAXED_ALLOCATION_LIMITS_EXP_NAME);
    extension(1, ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME);
    assert(relaxed_limits(driver) == XE_RELAXED_EXT);
    extension(0, ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME);
    extension(1, ZE_RELAXED_ALLOCATION_LIMITS_EXP_NAME);
    assert(relaxed_limits(driver) == XE_RELAXED_EXT);
    extensions[0].version = 0;
    assert(relaxed_limits(driver) == XE_RELAXED_EXP);
#endif
    prefill_capabilities(driver);
    xe_engine e = {0};
    e.gpu.context = (ze_context_handle_t)(uintptr_t)1;
    e.gpu.device = (ze_device_handle_t)(uintptr_t)1;
    e.gpu.max_mem_alloc_size = limit = gib;
    e.gpu.relaxed_limits = XE_RELAXED_EXP;
    allocate(&e, 100 * 1024 * 1024, 0);
    allocate(&e, gib - 1, 0);
    allocate(&e, gib + 1, ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC);
    allocate(&e, cache, ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC);
#ifdef ZE_RELAXED_ALLOCATION_LIMITS_EXT_NAME
    e.gpu.relaxed_limits = XE_RELAXED_EXT;
    allocate(&e, cache, ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXT_DESC);
#endif
    e.gpu.relaxed_limits = XE_RELAXED_NONE;
    e.gpu.max_mem_alloc_size = limit = 16 * gib;
    allocate(&e, cache, 0);
    e.gpu.max_mem_alloc_size = limit = gib;
    allocate(&e, 100 * 1024 * 1024, 0);
    prefill_reserve(&e);
    failure(&e, cache, "driver does not support relaxed allocation limits");
    e.gpu.relaxed_limits = XE_RELAXED_EXP;
    allocation_result = ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
    failure(&e, cache, "0x70000003 allocating 2684354560 bytes "
            "(device limit 1073741824, relaxed limits enabled)");
    failure(&e, 100 * 1024 * 1024, "0x70000003 allocating 104857600 bytes "
            "(device limit 1073741824, relaxed limits disabled)");
    puts("GPU allocation limits: PASS");
    return 0;
}
