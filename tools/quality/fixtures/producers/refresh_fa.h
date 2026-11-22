#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

struct attention_route {
    ggml_backend_dev_t device;
    unsigned flash = 0;
    unsigned plain = 0;
    unsigned elsewhere = 0;
    unsigned other_kv = 0;
};

static bool trace_attention(ggml_tensor *tensor, bool ask, void *user_data) {
    if (!ask) return true;
    const bool flash = tensor->op == GGML_OP_FLASH_ATTN_EXT;
    const bool plain = tensor->op == GGML_OP_SOFT_MAX &&
                       std::strstr(ggml_get_name(tensor), "kq_soft_max") != nullptr;
    if (!flash && !plain) return false;
    auto &route = *static_cast<attention_route *>(user_data);
    if (!tensor->buffer ||
        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer)) != route.device)
        ++route.elsewhere;
    if (flash) {
        ++route.flash;
        if (!tensor->src[1] || !tensor->src[2] ||
            tensor->src[1]->type != GGML_TYPE_F16 || tensor->src[2]->type != GGML_TYPE_F16)
            ++route.other_kv;
    }
    if (plain) ++route.plain;
    return false;
}

static bool configure_attention(llama_context_params &params, attention_route &route) {
    const char *mode = std::getenv("VULKAN_REFRESH_FA");
    if (!mode || (std::strcmp(mode, "on") && std::strcmp(mode, "off")))
        throw std::runtime_error("VULKAN_REFRESH_FA must be on or off");
    const bool enabled = std::strcmp(mode, "on") == 0;
    params.flash_attn_type = enabled ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (std::getenv("VULKAN_REFRESH_TRACE")) {
        params.cb_eval = trace_attention;
        params.cb_eval_user_data = &route;
    }
    std::fprintf(stderr, "Vulkan FA requested=%s, K/V=f16, full layer and KQV/op offload\n", mode);
    return enabled;
}
