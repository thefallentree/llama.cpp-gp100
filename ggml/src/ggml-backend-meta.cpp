#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// phantom backend device (zero-RAM / zero-VRAM remote slot placeholder for SPMD Meta)
//

struct ggml_backend_phantom_device_context {
    int                slot_id;
    ggml_backend_dev_t mirror_dev;
    std::string        name;
    std::string        description;
};

struct ggml_backend_phantom_buft_context {
    ggml_backend_dev_t mirror_dev;
};

static const char * ggml_backend_phantom_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return "Phantom";
}

static void ggml_backend_phantom_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
}

static void * ggml_backend_phantom_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x100000000ULL;
}

static enum ggml_status ggml_backend_phantom_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_phantom_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(value);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_phantom_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_phantom_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(tensor);
    GGML_UNUSED(data);
    GGML_UNUSED(offset);
    GGML_UNUSED(size);
}

static void ggml_backend_phantom_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static void ggml_backend_phantom_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
}

static const ggml_backend_buffer_i ggml_backend_phantom_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_phantom_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_phantom_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_phantom_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_phantom_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_phantom_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_phantom_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_phantom_buffer_clear,
    /* .reset           = */ ggml_backend_phantom_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_phantom(ggml_backend_buffer_t buffer) {
    return buffer != nullptr && buffer->iface.free_buffer == ggml_backend_phantom_buffer_iface.free_buffer;
}

static ggml_backend_buffer_t ggml_backend_phantom_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    return ggml_backend_buffer_init(buft, ggml_backend_phantom_buffer_iface, nullptr, size);
}

static size_t ggml_backend_phantom_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const auto * ctx = (const ggml_backend_phantom_buft_context *) buft->context;
    return ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(ctx->mirror_dev));
}

static size_t ggml_backend_phantom_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const auto * ctx = (const ggml_backend_phantom_buft_context *) buft->context;
    return ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(ctx->mirror_dev));
}

static size_t ggml_backend_phantom_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const auto * ctx = (const ggml_backend_phantom_buft_context *) buft->context;
    return ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(ctx->mirror_dev), tensor);
}

static bool ggml_backend_phantom_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i ggml_backend_phantom_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_phantom_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_phantom_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_phantom_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_phantom_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_phantom_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_phantom_buffer_type_is_host,
};

static bool ggml_backend_buft_is_phantom(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_phantom_buffer_type_iface.get_name;
}

static ggml_guid_t ggml_backend_phantom_guid() {
    static ggml_guid guid = {0x70, 0x68, 0x61, 0x6e, 0x74, 0x6f, 0x6d, 0x2d, 0x6b, 0x33, 0x2d, 0x73, 0x70, 0x6d, 0x64, 0x01};
    return &guid;
}

static const char * ggml_backend_phantom_get_name(ggml_backend_t backend) {
    return ggml_backend_dev_name(backend->device);
}

static void ggml_backend_phantom_free(ggml_backend_t backend) {
    delete backend;
}

static void ggml_backend_phantom_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend); GGML_UNUSED(tensor); GGML_UNUSED(data); GGML_UNUSED(offset); GGML_UNUSED(size);
}

static void ggml_backend_phantom_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(backend); GGML_UNUSED(tensor); GGML_UNUSED(data); GGML_UNUSED(offset); GGML_UNUSED(size);
}

static void ggml_backend_phantom_synchronize(ggml_backend_t backend) {
    GGML_UNUSED(backend);
}

static enum ggml_status ggml_backend_phantom_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_UNUSED(backend); GGML_UNUSED(cgraph);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_phantom_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_UNUSED(backend); GGML_UNUSED(event);
}

static void ggml_backend_phantom_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_UNUSED(backend); GGML_UNUSED(event);
}

static const ggml_backend_i ggml_backend_phantom_i = {
    /* .get_name                = */ ggml_backend_phantom_get_name,
    /* .free                    = */ ggml_backend_phantom_free,
    /* .set_tensor_async        = */ ggml_backend_phantom_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_phantom_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_phantom_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_phantom_graph_compute,
    /* .event_record            = */ ggml_backend_phantom_event_record,
    /* .event_wait              = */ ggml_backend_phantom_event_wait,
    /* .graph_optimize          = */ nullptr,
};

bool ggml_backend_is_phantom(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_phantom_i.get_name;
}

static const char * ggml_backend_phantom_device_get_name(ggml_backend_dev_t dev) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_phantom_device_get_description(ggml_backend_dev_t dev) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_phantom_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    ggml_backend_dev_memory(ctx->mirror_dev, free, total);
}

static enum ggml_backend_dev_type ggml_backend_phantom_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_phantom_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    ggml_backend_dev_get_props(ctx->mirror_dev, props);
    props->name                      = ctx->name.c_str();
    props->description               = ctx->description.c_str();
    props->type                      = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->device_id                 = nullptr;
    props->caps.host_buffer          = false;
    props->caps.buffer_from_host_ptr = false;
}

static ggml_backend_t ggml_backend_phantom_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_phantom_guid();
    backend->iface   = ggml_backend_phantom_i;
    backend->device  = dev;
    backend->context = nullptr;
    return backend;
}

static ggml_backend_buffer_type_t ggml_backend_phantom_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::mutex mu;
    static std::vector<std::unique_ptr<ggml_backend_phantom_buft_context>> ctxs;
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> bufts;
    std::lock_guard<std::mutex> lock(mu);
    auto it = bufts.find(dev);
    if (it != bufts.end()) {
        return &it->second;
    }
    const auto * dev_ctx = (const ggml_backend_phantom_device_context *) dev->context;
    ctxs.push_back(std::make_unique<ggml_backend_phantom_buft_context>(ggml_backend_phantom_buft_context{ dev_ctx->mirror_dev }));
    struct ggml_backend_buffer_type bt = {
        /* .iface   = */ ggml_backend_phantom_buffer_type_iface,
        /* .device  = */ dev,
        /* .context = */ ctxs.back().get(),
    };
    return &bufts.emplace(dev, bt).first->second;
}

static ggml_backend_buffer_type_t ggml_backend_phantom_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    return ggml_backend_dev_host_buffer_type(ctx->mirror_dev);
}

static bool ggml_backend_phantom_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    const auto * ctx = (const ggml_backend_phantom_device_context *) dev->context;
    return ggml_backend_dev_supports_op(ctx->mirror_dev, op);
}

static bool ggml_backend_phantom_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_phantom(buft) && ggml_backend_buft_get_device(buft) == dev;
}

static ggml_backend_event_t ggml_backend_phantom_device_event_new(ggml_backend_dev_t dev) {
    return new ggml_backend_event{ dev, nullptr };
}

static void ggml_backend_phantom_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    delete event;
}

static void ggml_backend_phantom_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    GGML_UNUSED(event);
}

static const ggml_backend_device_i ggml_backend_phantom_device_iface = {
    /* .get_name             = */ ggml_backend_phantom_device_get_name,
    /* .get_description      = */ ggml_backend_phantom_device_get_description,
    /* .get_memory           = */ ggml_backend_phantom_device_get_memory,
    /* .get_type             = */ ggml_backend_phantom_device_get_type,
    /* .get_props            = */ ggml_backend_phantom_device_get_props,
    /* .init_backend         = */ ggml_backend_phantom_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_phantom_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_phantom_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_phantom_device_supports_op,
    /* .supports_buft        = */ ggml_backend_phantom_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ ggml_backend_phantom_device_event_new,
    /* .event_free           = */ ggml_backend_phantom_device_event_free,
    /* .event_synchronize    = */ ggml_backend_phantom_device_event_synchronize,
};

bool ggml_backend_dev_is_phantom(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_phantom_device_iface.get_name;
}

ggml_backend_dev_t ggml_backend_phantom_device(int slot_id, ggml_backend_dev_t mirror_dev) {
    GGML_ASSERT(mirror_dev != nullptr);
    static std::mutex mu;
    static std::vector<std::unique_ptr<ggml_backend_phantom_device_context>> ctxs;
    static std::map<std::pair<int, ggml_backend_dev_t>, struct ggml_backend_device> devs;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(slot_id, mirror_dev);
    auto it = devs.find(key);
    if (it != devs.end()) {
        return &it->second;
    }
    auto ctx = std::make_unique<ggml_backend_phantom_device_context>();
    ctx->slot_id     = slot_id;
    ctx->mirror_dev  = mirror_dev;
    ctx->name        = "Phantom" + std::to_string(slot_id);
    ctx->description = std::string("Phantom(") + ggml_backend_dev_name(mirror_dev) + ")";
    ctxs.push_back(std::move(ctx));
    struct ggml_backend_device dev = {
        /* .iface   = */ ggml_backend_phantom_device_iface,
        /* .reg     = */ nullptr,
        /* .context = */ ctxs.back().get(),
    };
    return &devs.emplace(key, dev).first->second;
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    bool        host_split = false;
    std::string base_host_name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ true,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ true,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                 = props->caps.async                 && tmp_props.caps.async;
        props->caps.host_buffer           = props->caps.host_buffer           && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr  = props->caps.buffer_from_host_ptr  && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events                = props->caps.events                && tmp_props.caps.events;
        props->caps.mmap_support          = props->caps.mmap_support          && tmp_props.caps.mmap_support;
        props->caps.fast_async_host_input = props->caps.fast_async_host_input && tmp_props.caps.fast_async_host_input;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op)) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const auto & simple_devs = meta_dev_ctx->simple_devs;
    for (size_t i = 0; i < simple_devs.size(); i++) {
        ggml_backend_dev_t simple_dev = simple_devs[i];
        ggml_backend_dev_t check_dev  = simple_dev;
        if (ggml_backend_dev_is_phantom(simple_dev)) {
            const auto * pctx = (const ggml_backend_phantom_device_context *) simple_dev->context;
            check_dev = pctx->mirror_dev;
            bool dup = false;
            for (size_t j = 0; j < simple_devs.size(); j++) {
                if (simple_devs[j] == check_dev) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                for (size_t j = 0; j < i; j++) {
                    if (ggml_backend_dev_is_phantom(simple_devs[j]) &&
                            ((const ggml_backend_phantom_device_context *) simple_devs[j]->context)->mirror_dev == check_dev) {
                        dup = true;
                        break;
                    }
                }
            }
            if (dup) {
                continue;
            }
        }
        if (!ggml_backend_dev_supports_op(check_dev, op)) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    if (!ggml_backend_buft_is_meta(buft)) {
        return false;
    }
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

struct ggml_backend_meta_event {
    std::vector<ggml_backend_event_t> simple_events;
};

static bool ggml_backend_meta_simple_devs_match(ggml_backend_dev_t dev_a, ggml_backend_dev_t dev_b) {
    if (!ggml_backend_dev_is_meta(dev_a) || !ggml_backend_dev_is_meta(dev_b)) {
        return false;
    }
    const ggml_backend_meta_device_context * ctx_a = (const ggml_backend_meta_device_context *) dev_a->context;
    const ggml_backend_meta_device_context * ctx_b = (const ggml_backend_meta_device_context *) dev_b->context;
    return ctx_a->simple_devs == ctx_b->simple_devs;
}

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    std::vector<ggml_backend_event_t> simple_events;
    simple_events.reserve(meta_dev_ctx->simple_devs.size());
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_event_t ev = ggml_backend_event_new(simple_dev);
        if (ev == nullptr) {
            for (ggml_backend_event_t created : simple_events) {
                ggml_backend_event_free(created);
            }
            return nullptr;
        }
        simple_events.push_back(ev);
    }

    ggml_backend_meta_event * ev_ctx = new ggml_backend_meta_event{ std::move(simple_events) };
    ggml_backend_event_t event = new ggml_backend_event{
        /* .device  = */ dev,
        /* .context = */ ev_ctx,
    };
    return event;
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    if (event == nullptr) {
        return;
    }
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_meta_event * ev_ctx = (ggml_backend_meta_event *) event->context;
    for (ggml_backend_event_t ev : ev_ctx->simple_events) {
        ggml_backend_event_free(ev);
    }
    delete ev_ctx;
    delete event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    GGML_ASSERT(event != nullptr);
    const ggml_backend_meta_event * ev_ctx = (const ggml_backend_meta_event *) event->context;
    for (ggml_backend_event_t ev : ev_ctx->simple_events) {
        ggml_backend_event_synchronize(ev);
    }
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ ggml_backend_meta_device_event_new,
    /* .event_free           = */ ggml_backend_meta_device_event_free,
    /* .event_synchronize    = */ ggml_backend_meta_device_event_synchronize,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    std::vector<ggml_backend_buffer_type_t> alloc_size_bufts;
    bool all_standard_nbytes    = false;
    bool all_std_or_cuda_nbytes = false;
    bool has_null_alloc_size    = false;

    std::string name;
    bool        host_split = false;
    std::string base_host_name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";

        if (!this->simple_bufts.empty()) {
            all_standard_nbytes    = true;
            all_std_or_cuda_nbytes = true;
            alloc_size_bufts.reserve(this->simple_bufts.size());

            auto is_cuda_standard_buft = [](ggml_backend_buffer_type_t b) -> bool {
                if (b->device == nullptr || b->iface.get_alloc_size == nullptr) {
                    return false;
                }
                const char * bname = ggml_backend_buft_name(b);
                if (bname == nullptr || std::strncmp(bname, "CUDA", 4) != 0 || bname[4] < '0' || bname[4] > '9') {
                    return false;
                }
                for (const char * p = bname + 4; *p != '\0'; ++p) {
                    if (*p < '0' || *p > '9') {
                        return false;
                    }
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(b->device);
                const char * rname = reg != nullptr ? ggml_backend_reg_name(reg) : nullptr;
                return rname != nullptr && std::strcmp(rname, "CUDA") == 0;
            };

            for (ggml_backend_buffer_type_t sb : this->simple_bufts) {
                // Unwrap phantom bufts to their mirrored device buft (exact equivalent of phantom's get_alloc_size).
                for (int depth = 0; depth < 8 && ggml_backend_buft_is_phantom(sb); depth++) {
                    const auto * pctx = (const ggml_backend_phantom_buft_context *) sb->context;
                    if (pctx == nullptr || pctx->mirror_dev == nullptr) {
                        break;
                    }
                    ggml_backend_buffer_type_t mirror_buft = ggml_backend_dev_buffer_type(pctx->mirror_dev);
                    if (mirror_buft == nullptr) {
                        break;
                    }
                    sb = mirror_buft;
                }

                if (sb->iface.get_alloc_size == nullptr) {
                    has_null_alloc_size = true;
                    continue;
                }

                all_standard_nbytes = false;
                if (!is_cuda_standard_buft(sb)) {
                    all_std_or_cuda_nbytes = false;
                }
                if (std::find(alloc_size_bufts.begin(), alloc_size_bufts.end(), sb) == alloc_size_bufts.end()) {
                    alloc_size_bufts.push_back(sb);
                }
            }
        }
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static bool ggml_backend_meta_fast_init();

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    if (ggml_backend_meta_fast_init()) {
        // CPU/host bufts with NULL get_alloc_size always return ggml_nbytes(tensor).
        // Verified CUDA device bufts return ggml_nbytes(tensor) for non-quantized, non-FLASH_ATTN_EXT tensors.
        if (meta_buft_ctx->all_standard_nbytes ||
                (meta_buft_ctx->all_std_or_cuda_nbytes &&
                 tensor->op != GGML_OP_FLASH_ATTN_EXT &&
                 !ggml_is_quantized(tensor->type))) {
            return ggml_nbytes(tensor);
        }
        size_t max_alloc_size = meta_buft_ctx->has_null_alloc_size ? ggml_nbytes(tensor) : 0;
        for (ggml_backend_buffer_type_t sb : meta_buft_ctx->alloc_size_bufts) {
            const size_t alloc_size = ggml_backend_buft_get_alloc_size(sb, tensor);
            max_alloc_size = std::max(max_alloc_size, alloc_size);
        }
        return max_alloc_size;
    }
    const size_t n_simple_bufts = meta_buft_ctx->simple_bufts.size();
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(meta_buft_ctx->simple_bufts[i], tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    if (((const ggml_backend_meta_buffer_type_context *) buft->context)->host_split) {
        // the slices are in host memory, the meta tensor itself has no address
        return false;
    }
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

ggml_backend_buffer_type_t ggml_backend_meta_device_host_split_buffer_type(ggml_backend_dev_t dev, ggml_backend_buffer_type_t host_buft) {
    static std::mutex mtx;
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    if (!ggml_backend_dev_is_meta(dev) || host_buft == nullptr) {
        return nullptr;
    }
    const std::string want_name = ggml_backend_buft_name(host_buft);
    std::lock_guard<std::mutex> lock(mtx);
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            const auto * bctx = (const ggml_backend_meta_buffer_type_context *) it->second.context;
            return bctx->base_host_name == want_name ? &it->second : nullptr;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    typedef ggml_backend_buffer_type_t (*cold_host_buft_t)(ggml_backend_dev_t);
    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(dev, i);
        if (ggml_backend_dev_is_phantom(simple_dev)) {
            // Remote SPMD slot: validate against the mirrored local device's host buffer type name,
            // but allocate a zero-RAM phantom buffer so we never reserve pinned host RAM for remote GPUs.
            const auto * pctx = (const ggml_backend_phantom_device_context *) simple_dev->context;
            ggml_backend_dev_t check_dev = pctx->mirror_dev;
            ggml_backend_buffer_type_t mirror_host = ggml_backend_dev_host_buffer_type(check_dev);
            if (mirror_host == nullptr || want_name != ggml_backend_buft_name(mirror_host)) {
                return nullptr;
            }
            simple_bufts.push_back(ggml_backend_dev_buffer_type(simple_dev));
            continue;
        }
        ggml_backend_reg_t simple_reg = ggml_backend_dev_backend_reg(simple_dev);
        cold_host_buft_t   cold_fn    = simple_reg != nullptr
            ? (cold_host_buft_t) ggml_backend_reg_get_proc_address(simple_reg, "ggml_backend_dev_cold_host_buffer_type")
            : nullptr;
        ggml_backend_buffer_type_t simple_host_buft = cold_fn != nullptr
            ? cold_fn(simple_dev)
            : ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr || want_name != ggml_backend_buft_name(simple_host_buft)) {
            return nullptr;
        }
        simple_bufts.push_back(simple_host_buft);
    }

    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);
    buft_ctx->host_split     = true;
    buft_ctx->base_host_name = want_name;
    buft_ctx->name           = std::string("Meta_") + want_name;

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
using meta_simple_tensor_array = std::array<ggml_tensor *, GGML_BACKEND_META_MAX_DEVICES>;

static constexpr uint32_t META_SS_NO_OVERFLOW          = UINT32_MAX;
static constexpr uint8_t  META_SS_FLAG_SYNC_SENSITIVE  = 1u << 0;
static constexpr uint8_t  META_SS_FLAG_OVERFLOW        = 1u << 1;
static constexpr uint8_t  META_SS_VALID_NO_SYNC        = 1u << 0;
static constexpr uint8_t  META_SS_VALID_SYNC           = 1u << 1;

struct meta_split_state_compact {
    enum ggml_backend_meta_split_axis axis;         // 4 bytes
    uint8_t                           n_segments;   // 1 byte
    uint8_t                           n_bufs;       // 1 byte
    uint8_t                           valid_mask;   // 1 byte
    uint8_t                           flags;        // 1 byte
    uint32_t                          overflow_idx; // 4 bytes
    uint32_t                          nr0;          // 4 bytes
    int64_t                           ne[8];        // 64 bytes
};
static_assert(sizeof(meta_split_state_compact) == 80, "meta_split_state_compact layout changed");

struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::unordered_map<const ggml_tensor *, meta_simple_tensor_array> simple_tensors;
    // Per-container split-state memoization indexed by (assume_sync ? 1 : 0).
    // Cleared whenever simple_tensors is cleared, on buffer reset, and per-tensor on init_tensor_impl.
    std::unordered_map<const ggml_tensor *, meta_split_state_compact> split_state_cache[2];
    // Flat overflow arena for rare n_segments != 1 || n_bufs > 8 (or GGML_META_FAST_INIT=0).
    std::vector<ggml_backend_meta_split_state> split_state_overflow;
    size_t cache_reserve_hint = 0;
    size_t min_free_bytes     = 0;
    bool   ss_has_uncommitted = false;

    void clear_simple_tensors() {
        simple_tensors.clear();
        split_state_cache[0].clear();
        split_state_cache[1].clear();
        split_state_overflow.clear();
        ss_has_uncommitted = false;
    }

    ggml_backend_meta_split_state unpack_split_state(const meta_split_state_compact & c) const {
        if ((c.flags & META_SS_FLAG_OVERFLOW) != 0) {
            return split_state_overflow[c.overflow_idx];
        }
        ggml_backend_meta_split_state full = {};
        full.axis       = c.axis;
        full.n_segments = c.n_segments;
        full.nr[0]      = c.nr0;
        for (size_t j = 0; j < c.n_bufs; j++) {
            full.ne[j] = c.ne[j];
        }
        return full;
    }

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
        min_free_bytes = ctxs.empty() ? 0 : ggml_get_mem_size(ctxs[0].get());
    }
    ggml_backend_meta_simple_tensor_container() {}
};

struct meta_ss_holder {
    meta_split_state_compact                          c     = {};
    const ggml_backend_meta_simple_tensor_container * owner = nullptr;
    std::unique_ptr<ggml_backend_meta_split_state>    local_full;

    const ggml_backend_meta_split_state * full_ptr() const {
        if ((c.flags & META_SS_FLAG_OVERFLOW) == 0) {
            return nullptr;
        }
        return local_full ? local_full.get() : &owner->split_state_overflow[c.overflow_idx];
    }

    int64_t ne0(size_t j) const {
        const auto * fp = full_ptr();
        return fp ? fp->ne[j] : c.ne[j];
    }

    int64_t ne_sum(size_t n_bufs, size_t j) const {
        const auto * fp = full_ptr();
        if (!fp) {
            return c.ne[j] * (int64_t) c.nr0;
        }
        int64_t sum = 0;
        for (size_t s = 0; s < fp->n_segments; s++) {
            sum += fp->ne[s * n_bufs + j] * (int64_t) fp->nr[s];
        }
        return sum;
    }

    uint32_t nr0() const {
        const auto * fp = full_ptr();
        return fp ? fp->nr[0] : c.nr0;
    }

    ggml_backend_meta_split_state to_full() const {
        const auto * fp = full_ptr();
        if (fp) {
            return *fp;
        }
        ggml_backend_meta_split_state ret = {};
        ret.axis       = c.axis;
        ret.n_segments = c.n_segments;
        ret.nr[0]      = c.nr0;
        for (size_t j = 0; j < c.n_bufs; j++) {
            ret.ne[j] = c.ne[j];
        }
        return ret;
    }
};

static meta_split_state_compact meta_pack_split_state(
        ggml_backend_meta_simple_tensor_container & stc,
        const meta_ss_holder & h,
        size_t n_bufs,
        bool sync_sensitive,
        bool force_overflow) {
    meta_split_state_compact c = {};
    c.axis         = h.c.axis;
    c.n_bufs       = (uint8_t) n_bufs;
    c.flags        = sync_sensitive ? META_SS_FLAG_SYNC_SENSITIVE : 0;
    c.overflow_idx = META_SS_NO_OVERFLOW;

    const ggml_backend_meta_split_state * fp = h.full_ptr();
    if (fp != nullptr) {
        c.axis       = fp->axis;
        c.n_segments = (uint8_t) fp->n_segments;
        c.nr0        = fp->nr[0];
        if (!force_overflow && fp->n_segments == 1 && n_bufs <= 8) {
            for (size_t j = 0; j < n_bufs; j++) {
                c.ne[j] = fp->ne[j];
            }
            return c;
        }
        c.flags |= META_SS_FLAG_OVERFLOW;
        if (!force_overflow && h.local_full == nullptr && h.owner == &stc) {
            c.overflow_idx = h.c.overflow_idx;
            for (size_t j = 0; j < n_bufs && j < 8; j++) {
                c.ne[j] = fp->ne[j];
            }
        } else {
            // Copy before push_back: fp may reference stc.split_state_overflow and be invalidated on reallocation.
            const ggml_backend_meta_split_state full_copy = *fp;
            GGML_ASSERT(stc.split_state_overflow.size() < UINT32_MAX);
            c.overflow_idx = (uint32_t) stc.split_state_overflow.size();
            stc.split_state_overflow.push_back(full_copy);
            for (size_t j = 0; j < n_bufs && j < 8; j++) {
                c.ne[j] = full_copy.ne[j];
            }
        }
        return c;
    }

    c.n_segments = h.c.n_segments;
    c.nr0        = h.c.nr0;
    if (!force_overflow && c.n_segments == 1 && n_bufs <= 8) {
        for (size_t j = 0; j < n_bufs; j++) {
            c.ne[j] = h.c.ne[j];
        }
        return c;
    }
    ggml_backend_meta_split_state full = h.to_full();
    GGML_ASSERT(stc.split_state_overflow.size() < UINT32_MAX);
    c.flags |= META_SS_FLAG_OVERFLOW;
    c.overflow_idx = (uint32_t) stc.split_state_overflow.size();
    stc.split_state_overflow.push_back(full);
    for (size_t j = 0; j < n_bufs && j < 8; j++) {
        c.ne[j] = full.ne[j];
    }
    return c;
}

static bool ggml_backend_meta_fast_init() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_META_FAST_INIT");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of META_STC_SLOTS "compute" containers to hold external views so multiple
    //     cached graphs (e.g. target T=1/T=4 and draft process/draft) can coexist without wiping each other's views.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    static constexpr int META_STC_SLOTS = 64;
    static_assert(META_STC_SLOTS <= 64, "stc_nonempty_mask requires META_STC_SLOTS <= 64");
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[META_STC_SLOTS];
    uint64_t stc_compute_gen[META_STC_SLOTS] = {};
    uint64_t stc_nonempty_mask = 0;
    ggml_init_params params_compute_saved = {};
    int n_simple_bufts_saved = 0;
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    uint64_t buf_id            = 0;
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            const ggml_init_params & params_compute,
            const size_t n_simple_bufts,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)),
              params_compute_saved(params_compute),
              n_simple_bufts_saved((int) n_simple_bufts) {
        static std::atomic<uint64_t> next_buf_id{1};
        buf_id = next_buf_id++;
        ensure_stc_slot(0);
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & ensure_stc_slot(int slot) {
        GGML_ASSERT(slot >= 0 && slot < META_STC_SLOTS);
        auto & stc = stc_compute[slot];
        if (stc.ctxs.empty() && n_simple_bufts_saved > 0) {
            stc = ggml_backend_meta_simple_tensor_container(params_compute_saved, n_simple_bufts_saved);
            const size_t max_tensors = params_compute_saved.mem_size / ggml_tensor_overhead();
            stc.cache_reserve_hint = std::min<size_t>(16384, std::max<size_t>(1024, max_tensors));
        }
        return stc;
    }

    void clear_stc_slot(int slot) {
        GGML_ASSERT(slot >= 0 && slot < META_STC_SLOTS);
        auto & stc = ensure_stc_slot(slot);
        for (ggml_context_ptr & ctx : stc.ctxs) {
            ggml_reset(ctx.get());
        }
        stc.min_free_bytes = stc.ctxs.empty() ? 0 : ggml_get_mem_size(stc.ctxs[0].get());
        stc.clear_simple_tensors();
        stc_nonempty_mask &= ~(1ull << slot);
        stc_compute_gen[slot]++;
    }

    static int highest_bit_index(uint64_t m) {
#if defined(__GNUC__) || defined(__clang__)
        return 63 - __builtin_clzll(m);
#else
        int idx = 63;
        while ((m & (1ull << idx)) == 0) {
            idx--;
        }
        return idx;
#endif
    }

    bool find_simple_entry(
            const ggml_tensor * tensor,
            ggml_backend_meta_simple_tensor_container ** out_stc,
            const meta_simple_tensor_array ** out_vec,
            int * out_slot = nullptr) {
        if (!stc_static.simple_tensors.empty()) {
            if (auto it = stc_static.simple_tensors.find(tensor); it != stc_static.simple_tensors.end()) {
                if (out_stc) {
                    *out_stc = &stc_static;
                }
                if (out_vec) {
                    *out_vec = &it->second;
                }
                if (out_slot) {
                    *out_slot = -1;
                }
                return true;
            }
        }
        if (stc_nonempty_mask == 0) {
            return false;
        }
        int skip_slot = -1;
        if (ggml_backend_meta_fast_init() && stc_static.simple_tensors.empty()) {
            const int cur_slot = stc_compute_index;
            if (cur_slot >= 0 && cur_slot < META_STC_SLOTS && (stc_nonempty_mask & (1ull << cur_slot)) != 0) {
                auto & m = stc_compute[cur_slot].simple_tensors;
                if (auto it = m.find(tensor); it != m.end()) {
                    if (out_stc) {
                        *out_stc = &stc_compute[cur_slot];
                    }
                    if (out_vec) {
                        *out_vec = &it->second;
                    }
                    if (out_slot) {
                        *out_slot = cur_slot;
                    }
                    return true;
                }
                skip_slot = cur_slot;
            }
        }
        const uint64_t rem_mask = skip_slot >= 0 ? (stc_nonempty_mask & ~(1ull << skip_slot)) : stc_nonempty_mask;
        if (rem_mask == 0) {
            return false;
        }
        const uint64_t low_mask  = rem_mask & (stc_compute_index == 63 ? ~0ull : ((1ull << (stc_compute_index + 1)) - 1ull));
        const uint64_t high_mask = rem_mask & ~low_mask;
        for (uint32_t pass = 0; pass < 2; pass++) {
            uint64_t mask = pass == 0 ? low_mask : high_mask;
            while (mask != 0) {
                const int slot = highest_bit_index(mask);
                mask &= ~(1ull << slot);
                auto & m = stc_compute[slot].simple_tensors;
                if (auto it = m.find(tensor); it != m.end()) {
                    if (out_stc) {
                        *out_stc = &stc_compute[slot];
                    }
                    if (out_vec) {
                        *out_vec = &it->second;
                    }
                    if (out_slot) {
                        *out_slot = slot;
                    }
                    return true;
                }
            }
        }
        return false;
    }

    const meta_simple_tensor_array * find_simple_tensors(const ggml_tensor * tensor, int * out_slot = nullptr) {
        const meta_simple_tensor_array * vec = nullptr;
        if (find_simple_entry(tensor, nullptr, &vec, out_slot)) {
            return vec;
        }
        return nullptr;
    }

    ggml_backend_meta_simple_tensor_container * find_simple_tensor_container(const ggml_tensor * tensor, int * out_slot = nullptr) {
        ggml_backend_meta_simple_tensor_container * stc = nullptr;
        if (find_simple_entry(tensor, &stc, nullptr, out_slot)) {
            return stc;
        }
        return nullptr;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor, bool * out_is_fallback = nullptr) {
        if (auto * stc = find_simple_tensor_container(tensor)) {
            if (out_is_fallback) {
                *out_is_fallback = false;
            }
            return *stc;
        }
        if (out_is_fallback) {
            *out_is_fallback = true;
        }
        return stc_compute[stc_compute_index];
    }
};

static std::mutex g_meta_live_bufs_mu;
static std::unordered_set<ggml_backend_buffer_t> g_meta_live_bufs;

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    {
        std::lock_guard<std::mutex> lock(g_meta_live_bufs_mu);
        g_meta_live_bufs.erase(buffer);
    }
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    const auto * simple_vec = buf_ctx->find_simple_tensors(tensor);
    if (simple_vec == nullptr) {
        return nullptr;
    }
    return (*simple_vec)[index];
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static bool ggml_backend_meta_use_stc_ss_cache() {
    static const bool use_stc_ss_cache = []() {
        const char * env = getenv("GGML_META_SPLIT_STATE_CACHE");
        return env == nullptr || atoi(env) != 0;
    }();
    return use_stc_ss_cache;
}

static meta_ss_holder ggml_backend_meta_get_split_state_h(
        const struct ggml_tensor * tensor,
        bool assume_sync,
        bool * out_sync_sensitive = nullptr);

static meta_ss_holder ggml_backend_meta_get_split_state_h(
        ggml_backend_meta_simple_tensor_container & stc,
        const struct ggml_tensor * tensor,
        bool assume_sync,
        bool * out_sync_sensitive = nullptr,
        bool mark_uncommitted_on_insert = false,
        const ggml_backend_meta_simple_tensor_container * const * hint_src_stcs = nullptr,
        const ggml_backend_meta_simple_tensor_container * hint_view_src_stc = nullptr) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto make_ss = [&](enum ggml_backend_meta_split_axis axis, uint32_t nr0 = 1) -> meta_ss_holder {
        meta_ss_holder h;
        h.c.axis         = axis;
        h.c.n_segments   = 1;
        h.c.n_bufs       = (uint8_t) n_bufs;
        h.c.overflow_idx = META_SS_NO_OVERFLOW;
        h.c.nr0          = nr0;
        if (n_bufs > 8) {
            h.local_full = std::make_unique<ggml_backend_meta_split_state>();
            *h.local_full = {axis, {0}, {nr0}, 1};
            h.c.flags = META_SS_FLAG_OVERFLOW;
        }
        return h;
    };

    auto clone_ss = [&](const meta_ss_holder & src) -> meta_ss_holder {
        meta_ss_holder dst;
        dst.c     = src.c;
        dst.owner = nullptr;
        if (const auto * fp = src.full_ptr(); fp != nullptr) {
            dst.local_full = std::make_unique<ggml_backend_meta_split_state>(*fp);
        }
        return dst;
    };

    auto set_ss_axis = [&](meta_ss_holder & h, enum ggml_backend_meta_split_axis axis) {
        h.c.axis = axis;
        if (h.local_full != nullptr) {
            h.local_full->axis = axis;
        }
    };

    auto split_states_equal = [&](const meta_ss_holder & a, const meta_ss_holder & b) -> bool {
        if (a.c.axis != b.c.axis) {
            return false;
        }
        if (a.c.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne0(j) == 0) != (b.ne0(j) == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            if (a.ne_sum(n_bufs, j) != b.ne_sum(n_bufs, j)) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss, bool scalar_only) -> meta_ss_holder {
        meta_ss_holder ret = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        bool has_valid_src = false;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor ||
                    ggml_nelements(tensor->src[i]) == 0 ||
                    src_ss[i].c.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                continue;
            }
            has_valid_src = true;
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.c.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = clone_ss(src_ss[i]);
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
                break;
            }
        }
        if (!has_valid_src) {
            // No usable sources (all empty / dummy). Backend sampling pads a
            // row onto 0-output logits; inherit mirrored so alloc can proceed.
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (scalar_only && ret.c.axis >= 0 && ret.c.axis < GGML_MAX_DIMS) {
            ret = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }
        if (ret.c.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            fprintf(stderr, "[META_SPLIT_UNKNOWN] tensor=%s op=%s scalar_only=%d\n",
                    tensor->name, ggml_op_name(tensor->op), (int) scalar_only);
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] != nullptr) {
                    fprintf(stderr, "  src[%zu]=%s axis=%s ne=[%lld,%lld,%lld,%lld]\n",
                            i, tensor->src[i]->name, ggml_backend_meta_split_axis_name(src_ss[i].c.axis),
                            (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1],
                            (long long) tensor->src[i]->ne[2], (long long) tensor->src[i]->ne[3]);
                }
            }
        }
        GGML_ASSERT(ret.c.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        // An I64 ARGMAX over a vocab-sharded row is a packed max/location: every
        // non-empty shard yields one complete candidate per row and the readback
        // merges them by score and global column, so the result is mirrored.
        if (tensor->op == GGML_OP_ARGMAX && tensor->type == GGML_TYPE_I64 &&
                (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 ||
                 (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->src[0] != nullptr &&
                  tensor->src[0]->ne[1] == 1))) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // A TOP_K over a vocab-sharded row: every shard keeps its own top-k (its share of the k requested, the
        // shards being equal) and the result is their lists one after the other, split on axis 0; the indices
        // are local to the shard until the readback adds the shards' offsets (ggml_backend_meta_get_tensor_async).
        if (tensor->op == GGML_OP_TOP_K && strncmp(tensor->name, "preselect_ids", 13) == 0 &&
                src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].c.n_segments == 1) {
            const size_t n_bufs_local = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
            size_t n_shards = 0;
            for (size_t j = 0; j < n_bufs_local; j++) {
                n_shards += src_ss[0].ne0(j) > 0 ? 1 : 0;
            }
            if (n_shards > 1) {
                GGML_ASSERT(tensor->ne[0] % (int64_t) n_shards == 0 &&
                            "the top-k over a sharded row: k must be a multiple of the shard count");
                for (size_t j = 0; j < n_bufs_local; j++) {
                    GGML_ASSERT((src_ss[0].ne0(j) == 0 || src_ss[0].ne0(j) == tensor->src[0]->ne[0] / (int64_t) n_shards) &&
                                "the top-k over a sharded row: the shards must be equal");
                }
                return clone_ss(src_ss[0]);
            }
        }

        // A per-row op is still well defined under a nominal axis-0 split when
        // the whole row lives on backend 0 and every other shard is empty.
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            const size_t n_bufs_local = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
            bool only_backend_0 = src_ss[0].ne0(0) > 0;
            const auto * fp = src_ss[0].full_ptr();
            for (size_t s = 0; s < src_ss[0].c.n_segments; ++s) {
                for (size_t j = 1; j < n_bufs_local; ++j) {
                    const int64_t ne_sj = (s == 0) ? src_ss[0].ne0(j) : fp->ne[s*n_bufs_local + j];
                    only_backend_0 &= (ne_sj == 0);
                }
            }
            if (only_backend_0) {
                return clone_ss(src_ss[0]);
            }
            GGML_ABORT("%s: per-row op %s (%s) cannot consume a src split on axis 0 (n_bufs=%zu, segments=%zu)\n",
                       __func__, ggml_op_name(tensor->op), tensor->name, n_bufs_local, (size_t) src_ss[0].c.n_segments);
        }
        return clone_ss(src_ss[0]);
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (src_ss[0].c.axis >= 0 && src_ss[0].c.axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].c.axis] == 1 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return clone_ss(src_ss[0]);
        }
        if (src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].c.axis == src_ss[1].c.axis ||
           (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return clone_ss(src_ss[0]); // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].c.axis >= 0 && src_ss[1].c.axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].c.axis);
            return clone_ss(src_ss[1]);
        }
        if (src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].c.axis >= 0 && src_ss[0].c.axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].c.axis);
            return clone_ss(src_ss[0]);
        }
        if (src_ss[0].c.axis == src_ss[1].c.axis && src_ss[0].c.axis != concat_axis) {
            return clone_ss(src_ss[0]);
        }
        if (src_ss[0].c.axis == src_ss[1].c.axis && src_ss[0].c.axis == concat_axis &&
                concat_axis >= 0 && concat_axis < GGML_MAX_DIMS) {
            return make_ss(concat_axis);
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                concat_axis == GGML_BACKEND_SPLIT_AXIS_0) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_PARTIAL);
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss, bool cur_assume_sync, bool & cur_sync_sensitive) -> meta_ss_holder {
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            if (tensor->op == GGML_OP_MUL_MAT_ID && tensor->src[3] != nullptr && tensor->op_params[12] == 0x434f4c44) {
                GGML_ASSERT(src_ss[3].c.axis == src_ss[0].c.axis);
            }
            meta_ss_holder ret = clone_ss(src_ss[0]);
            set_ss_axis(ret, GGML_BACKEND_SPLIT_AXIS_0);
            ret.c.nr0        = 1;
            ret.c.n_segments = 1;
            if (ret.local_full != nullptr) {
                ret.local_full->nr[0]      = 1;
                ret.local_full->n_segments = 1;
            }
            return ret;
        }
        if (src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return clone_ss(src_ss[1]);
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->op == GGML_OP_MUL_MAT && src_ss[0].c.n_segments == 1 && src_ss[0].nr0() == 1 &&
                tensor->src[1]->type == GGML_TYPE_F32 && tensor->src[1]->nb[0] == sizeof(float)) {
            bool aligned = true;
            for (size_t j = 0; j < n_bufs; j++) {
                if (src_ss[0].ne0(j) % 4 != 0) {
                    aligned = false;
                    break;
                }
            }
            if (aligned) {
                cur_sync_sensitive = true;
                return make_ss(cur_assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL);
            }
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            cur_sync_sensitive = true;
            return make_ss(cur_assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL);
        }
        if (src_ss[0].c.axis == src_ss[1].c.axis && src_ss[0].c.axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].c.axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return clone_ss(src_ss[0]);
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].c.axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].c.axis < GGML_MAX_DIMS &&
                src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return clone_ss(src_ss[0]);
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].c.axis, tensor->src[1]->name, (int) src_ss[1].c.axis);
    };

    auto handle_reshape = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        switch (src_ss[0].c.axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].c.axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].c.n_segments == 1) {
                    const uint32_t nr0 = src_ss[0].nr0();
                    base_ne_in /= nr0;
                    if (src_ss[0].c.axis == ggml_n_dims(tensor->src[0]) - 1 && nr0 == 1) {
                        return make_ss(ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1));
                    }
                    if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && nr0 == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne0(j);
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return make_ss(GGML_BACKEND_SPLIT_AXIS_1);
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return make_ss(ggml_backend_meta_split_axis(dim), uint32_t(base_ne_out/base_ne_in));
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].c.n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr0()        == 1);
                        return make_ss(ggml_backend_meta_split_axis(dim));
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return clone_ss(src_ss[0]);
            }
            case GGML_BACKEND_SPLIT_AXIS_UNKNOWN: {
                return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            default: {
                GGML_ABORT("fatal error");
            }
        }
    };

    auto handle_cpy = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (src_ss[0].c.axis >= 0 && src_ss[0].c.axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        const int axis = src_ss[0].c.axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return clone_ss(src_ss[0]);
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return make_ss(ggml_backend_meta_split_axis(dim));
                }
            }
            if (tensor->nb[axis] == tensor->src[0]->nb[axis] && tensor->ne[axis] == tensor->src[0]->ne[axis] &&
                    (axis == 0 || tensor->ne[axis - 1]*tensor->nb[axis - 1] <= tensor->nb[axis]) &&
                    (axis == GGML_MAX_DIMS - 1 || tensor->nb[axis + 1] % tensor->src[0]->nb[axis + 1] == 0)) {
                return make_ss(ggml_backend_meta_split_axis(axis));
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return make_ss(ggml_backend_meta_split_axis(dim));
                }
            }
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return clone_ss(src_ss[0]);
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                meta_ss_holder ret = clone_ss(src_ss[0]);
                set_ss_axis(ret, ggml_backend_meta_split_axis(dim));
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
    };

    auto handle_permute = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        switch (src_ss[0].c.axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                const uint32_t nr0 = src_ss[0].nr0();
                GGML_ASSERT(src_ss[0].c.n_segments == 1 || nr0 == 1);
                return make_ss(ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].c.axis]), nr0);
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return clone_ss(src_ss[0]);
            }
            default: {
                GGML_ABORT("fatal error");
            }
        }
    };

    auto handle_transpose = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        switch (src_ss[0].c.axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                const uint32_t nr0 = src_ss[0].nr0();
                GGML_ASSERT(src_ss[0].c.n_segments == 1 || nr0 == 1);
                return make_ss(ggml_backend_meta_split_axis(int(src_ss[0].c.axis) ^ 1), nr0);
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return clone_ss(src_ss[0]);
            }
            default: {
                GGML_ABORT("fatal error");
            }
        }
    };

    auto handle_get_rows = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return clone_ss(src_ss[0]);
        }
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                tensor->src[1]->op == GGML_OP_TOP_K && strncmp(tensor->src[1]->name, "preselect_ids", 13) == 0 &&
                tensor->ne[0] == tensor->src[0]->ne[0]) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_1);
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        GGML_ASSERT(src_ss[0].c.axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return clone_ss(src_ss[0]);
    };

    auto handle_rope = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return clone_ss(src_ss[0]);
    };

    auto handle_pad = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (tensor->op_params[9] == 0x33383445) {
            GGML_ASSERT(src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0);
            GGML_ASSERT(src_ss[0].c.n_segments == 1 && src_ss[0].nr0() == 1);
            GGML_ASSERT(tensor->op_params[0] == 0 && tensor->op_params[1] == 768);
            meta_ss_holder out = clone_ss(src_ss[0]);
            for (size_t j = 0; j < src_ss[0].c.n_bufs; j++) {
                GGML_ASSERT(src_ss[0].ne0(j) == 384);
                out.c.ne[j] = 512;
            }
            return out;
        }
        // Backend sampling pads a dummy row onto logits so the graph stays
        // static when a sampler is inactive. That source can be empty (0
        // output rows) and therefore UNKNOWN; the dummy dest is mirrored.
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (src_ss[0].c.axis >= 0 && src_ss[0].c.axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].c.axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].c.axis + 1] == 0);
        }
        return clone_ss(src_ss[0]);
    };

    auto handle_flash_attn_ext = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        // every device reads its K/V heads through the full row lists
        GGML_ASSERT(tensor->src[5] == nullptr || src_ss[5].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        GGML_ASSERT(src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].c.axis == GGML_BACKEND_SPLIT_AXIS_0);
        return make_ss(GGML_BACKEND_SPLIT_AXIS_1);
    };

    auto handle_lightning_indexer = [&](
            const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    auto handle_flash_attn_sel = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        GGML_ASSERT(src_ss[3].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_2);
        GGML_ASSERT(src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_2);
        return make_ss(GGML_BACKEND_SPLIT_AXIS_1);
    };

    auto handle_ssm_conv = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        if (src_ss[0].c.axis == src_ss[1].c.axis) {
            if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return make_ss(GGML_BACKEND_SPLIT_AXIS_1);
            }
            if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return make_ss(GGML_BACKEND_SPLIT_AXIS_0);
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::array<meta_ss_holder, GGML_MAX_SRC> & src_ss) -> meta_ss_holder {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return clone_ss(src_ss[0]);
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].c.axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].c.axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].c.axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].c.axis == GGML_BACKEND_SPLIT_AXIS_0);
        return make_ss(GGML_BACKEND_SPLIT_AXIS_0);
    };

    auto calculate_split_state_for = [&](bool cur_assume_sync, bool & cur_sync_sensitive) -> meta_ss_holder {
        cur_sync_sensitive = false;
        if (ggml_nelements(tensor) == 0) {
            return make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            meta_ss_holder h;
            h.c.axis         = ret.axis;
            h.c.n_segments   = (uint8_t) ret.n_segments;
            h.c.n_bufs       = (uint8_t) n_bufs;
            h.c.overflow_idx = META_SS_NO_OVERFLOW;
            h.c.nr0          = ret.nr[0];
            if (ret.n_segments == 1 && n_bufs <= 8) {
                for (size_t j = 0; j < n_bufs; j++) {
                    h.c.ne[j] = ret.ne[j];
                }
            } else {
                h.c.flags = META_SS_FLAG_OVERFLOW;
                h.local_full = std::make_unique<ggml_backend_meta_split_state>(ret);
                for (size_t j = 0; j < n_bufs && j < 8; j++) {
                    h.c.ne[j] = ret.ne[j];
                }
            }
            return h;
        }

        if (tensor->op == GGML_OP_NONE) {
            if (tensor->view_src != nullptr) {
                // Full-tensor view created with ggml_view_tensor (including scheduler alloc_dep nodes
                // whose src[0..s] hold unrelated keep-alive tensors): transparent for the split state.
                // Dispatch through the 2-arg overload so each tensor is cached in its own buffer's stc.
                if (hint_view_src_stc != nullptr) {
                    return ggml_backend_meta_get_split_state_h(
                        *const_cast<ggml_backend_meta_simple_tensor_container *>(hint_view_src_stc),
                        tensor->view_src, cur_assume_sync, &cur_sync_sensitive);
                }
                return ggml_backend_meta_get_split_state_h(tensor->view_src, cur_assume_sync, &cur_sync_sensitive);
            }
            return make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        std::array<meta_ss_holder, GGML_MAX_SRC> src_ss;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor ||
                    ggml_nelements(tensor->src[i]) == 0) {
                src_ss[i] = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
                continue;
            }
            if (hint_src_stcs != nullptr && hint_src_stcs[i] != nullptr) {
                src_ss[i] = ggml_backend_meta_get_split_state_h(
                    *const_cast<ggml_backend_meta_simple_tensor_container *>(hint_src_stcs[i]),
                    tensor->src[i], /*assume_sync =*/ true);
            } else {
                src_ss[i] = ggml_backend_meta_get_split_state_h(tensor->src[i], /*assume_sync =*/ true);
            }
            GGML_ASSERT(src_ss[i].c.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        meta_ss_holder single_dev_ss = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = clone_ss(src_ss[i]);
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].c.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    cur_sync_sensitive = true;
                    return make_ss(cur_assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL);
                }
            } else if (tensor->op == GGML_OP_CPY) {
                GGML_ASSERT(src_ss[1].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        meta_ss_holder split_state;
        switch (tensor->op) {
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_ARGMAX: {
                if (tensor->type == GGML_TYPE_I32 &&
                        src_ss[0].c.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                        src_ss[0].c.n_segments == 1 && src_ss[0].c.nr0 == 1 &&
                        tensor->src[0]->type == GGML_TYPE_F32 &&
                        tensor->src[0]->ne[2] == 1 && tensor->src[0]->ne[3] == 1) {
                    split_state = make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss, cur_assume_sync, cur_sync_sensitive);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = make_ss(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FLASH_ATTN_SEL: {
                split_state = handle_flash_attn_sel(src_ss);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = make_ss(GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
            } break;
        }
        if (split_state.c.axis >= 0 && split_state.c.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs_local = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].c.axis < 0 || src_ss[i].c.axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    if (split_state.local_full != nullptr) {
                        auto & full = *split_state.local_full;
                        for (size_t j = 0; j < n_bufs_local; j++) {
                            // Take over ratio from src:
                            for (size_t s = 0; s < src_ss[i].c.n_segments; s++) {
                                full.ne[s*n_bufs_local + j] = 0;
                            }
                            full.ne[j] = src_ss[i].ne_sum(n_bufs_local, j) * tensor->ne[full.axis];
                            if (full.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].c.axis] != 0) {
                                const int64_t div = tensor->src[i]->ne[src_ss[i].c.axis] * full.nr[0];
                                GGML_ASSERT(full.ne[j] % div == 0);
                                full.ne[j] /= div;
                            }
                        }
                        for (size_t j = 0; j < n_bufs_local && j < 8; j++) {
                            split_state.c.ne[j] = full.ne[j];
                        }
                    } else {
                        for (size_t j = 0; j < n_bufs_local; j++) {
                            int64_t val = src_ss[i].ne_sum(n_bufs_local, j) * tensor->ne[split_state.c.axis];
                            if (val != 0 || tensor->src[i]->ne[src_ss[i].c.axis] != 0) {
                                const int64_t div = tensor->src[i]->ne[src_ss[i].c.axis] * split_state.c.nr0;
                                GGML_ASSERT(val % div == 0);
                                val /= div;
                            }
                            split_state.c.ne[j] = val;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.c.n_segments == 1);
                    for (size_t j = 0; j < n_bufs_local; j++) {
                        // Assert that ratio is consistent:
                        const int64_t sum = src_ss[i].ne_sum(n_bufs_local, j);
                        GGML_ASSERT(split_state.ne0(j)*split_state.nr0() * tensor->src[i]->ne[src_ss[i].c.axis]
                                                                == sum * tensor->ne[split_state.c.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    auto log_split_state = [&](const meta_ss_holder & ss_out) {
        std::string srcs_info;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (!srcs_info.empty()) {
                srcs_info += ", ";
            }
            const meta_ss_holder split_state =
                    ggml_backend_meta_get_split_state_h(tensor->src[i], true);
            const char * axis_name = ggml_backend_meta_split_axis_name(split_state.c.axis);
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                ne_info += std::to_string(split_state.ne0(j)) + "x" + std::to_string(split_state.nr0());
            }
            if (split_state.c.n_segments > 1) {
                ne_info += " +" + std::to_string(split_state.c.n_segments - 1) + "seg";
            }
            srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
        }
        std::string ne_info;
        for (size_t j = 0; j < n_bufs; j++) {
            if (!ne_info.empty()) {
                ne_info += ", ";
            }
            ne_info += std::to_string(ss_out.ne0(j)) + "x" + std::to_string(ss_out.nr0());
        }
        GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
            ggml_backend_meta_split_axis_name(ss_out.c.axis), ne_info.c_str());
    };

    const bool use_stc_ss_cache = ggml_backend_meta_use_stc_ss_cache();
    const bool fast_init        = ggml_backend_meta_fast_init();

    meta_ss_holder ret;
    if (use_stc_ss_cache) {
        const size_t cache_idx = assume_sync ? 1 : 0;
        auto & ss_cache = stc.split_state_cache[cache_idx];
        auto it = ss_cache.find(tensor);
        if (it != ss_cache.end()) {
            ret.c = it->second;
            if ((ret.c.flags & META_SS_FLAG_OVERFLOW) != 0) {
                ret.owner = &stc;
            }
            if (out_sync_sensitive != nullptr && (ret.c.flags & META_SS_FLAG_SYNC_SENSITIVE) != 0) {
                *out_sync_sensitive = true;
            }
        } else {
            bool sync_sensitive = false;
            ret = calculate_split_state_for(assume_sync, sync_sensitive);
            if (mark_uncommitted_on_insert) {
                stc.ss_has_uncommitted = true;
            }
            // Do not hold an iterator across calculate_split_state_for() because recursive calls may rehash ss_cache.
            meta_split_state_compact packed = meta_pack_split_state(
                stc, ret, n_bufs, sync_sensitive, /*force_overflow =*/ !fast_init);
            if (fast_init && !sync_sensitive) {
                packed.valid_mask = META_SS_VALID_NO_SYNC | META_SS_VALID_SYNC;
                stc.split_state_cache[0][tensor] = packed;
                stc.split_state_cache[1][tensor] = packed;
                if (buf_ctx->debug > 0 && assume_sync) {
                    bool verify_ss = false;
                    const meta_ss_holder verify = calculate_split_state_for(false, verify_ss);
                    GGML_ASSERT(!verify_ss);
                    GGML_ASSERT(verify.c.axis == packed.axis);
                }
            } else {
                packed.valid_mask = assume_sync ? META_SS_VALID_SYNC : META_SS_VALID_NO_SYNC;
                stc.split_state_cache[cache_idx][tensor] = packed;
            }
            ret.c = packed;
            ret.local_full.reset();
            ret.owner = (packed.flags & META_SS_FLAG_OVERFLOW) != 0 ? &stc : nullptr;
            if (out_sync_sensitive != nullptr && sync_sensitive) {
                *out_sync_sensitive = true;
            }
            if (buf_ctx->debug > 0) {
                log_split_state(ret);
            }
        }
    } else {
        const std::pair key = std::make_pair(tensor, assume_sync);
        auto it = buf_ctx->split_state_cache.find(key);
        if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
            buf_ctx->split_state_cache.clear();
            it = buf_ctx->split_state_cache.end();
        }

        if (it == buf_ctx->split_state_cache.end()) {
            bool sync_sensitive = false;
            ret = calculate_split_state_for(assume_sync, sync_sensitive);
            auto & entry = buf_ctx->split_state_cache[key];
            entry.first = ret.to_full();
            memcpy(entry.second, tensor, sizeof(entry.second));
            if (out_sync_sensitive != nullptr && sync_sensitive) {
                *out_sync_sensitive = true;
            }
            if (buf_ctx->debug > 0) {
                log_split_state(ret);
            }
        } else {
            const auto & full = it->second.first;
            ret.c.axis         = full.axis;
            ret.c.n_segments   = (uint8_t) full.n_segments;
            ret.c.n_bufs       = (uint8_t) n_bufs;
            ret.c.overflow_idx = META_SS_NO_OVERFLOW;
            ret.c.nr0          = full.nr[0];
            if (full.n_segments == 1 && n_bufs <= 8) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ret.c.ne[j] = full.ne[j];
                }
            } else {
                ret.c.flags = META_SS_FLAG_OVERFLOW;
                ret.local_full = std::make_unique<ggml_backend_meta_split_state>(full);
                for (size_t j = 0; j < n_bufs && j < 8; j++) {
                    ret.c.ne[j] = full.ne[j];
                }
            }
        }
    }
#ifndef NDEBUG
    if (ret.c.axis >= 0 && ret.c.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t j = 0; j < n_bufs; j++) {
            ne_ret += ret.ne_sum(n_bufs, j);
        }
        assert(ne_ret == tensor->ne[int(ret.c.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static meta_ss_holder ggml_backend_meta_get_split_state_h(
        const struct ggml_tensor * tensor, bool assume_sync, bool * out_sync_sensitive) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        meta_ss_holder h;
        h.c.axis         = GGML_BACKEND_SPLIT_AXIS_UNKNOWN;
        h.c.n_segments   = 1;
        h.c.n_bufs       = 0;
        h.c.overflow_idx = META_SS_NO_OVERFLOW;
        h.c.nr0          = 1;
        return h;
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    bool is_fallback = false;
    auto & stc = buf_ctx->get_simple_tensor_container(tensor, &is_fallback);
    return ggml_backend_meta_get_split_state_h(stc, tensor, assume_sync, out_sync_sensitive, is_fallback);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    return ggml_backend_meta_get_split_state_h(tensor, assume_sync).to_full();
}

static enum ggml_backend_meta_split_axis ggml_backend_meta_get_split_axis_in(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    if (ggml_backend_meta_use_stc_ss_cache()) {
        auto & ss_cache = stc.split_state_cache[assume_sync ? 1 : 0];
        auto it = ss_cache.find(tensor);
        if (it != ss_cache.end()) {
            return it->second.axis;
        }
    }
    return ggml_backend_meta_get_split_state_h(stc, tensor, assume_sync).c.axis;
}

static enum ggml_backend_meta_split_axis ggml_backend_meta_get_split_axis(
        const struct ggml_tensor * tensor, bool assume_sync) {
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));
        return GGML_BACKEND_SPLIT_AXIS_UNKNOWN;
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    bool is_fallback = false;
    auto & stc = buf_ctx->get_simple_tensor_container(tensor, &is_fallback);
    if (ggml_backend_meta_use_stc_ss_cache()) {
        auto & ss_cache = stc.split_state_cache[assume_sync ? 1 : 0];
        auto it = ss_cache.find(tensor);
        if (it != ss_cache.end()) {
            return it->second.axis;
        }
    }
    return ggml_backend_meta_get_split_state_h(stc, tensor, assume_sync, nullptr, is_fallback).c.axis;
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static bool ggml_backend_meta_set_compute_names() {
    static const bool enabled = []() {
        const char * op_prof = getenv("GGML_CUDA_OP_PROFILE");
        const char * sched_dbg = getenv("GGML_SCHED_DEBUG");
        return (op_prof != nullptr && atoi(op_prof) != 0) ||
               (sched_dbg != nullptr && atoi(sched_dbg) != 0);
    }();
    return enabled;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(
        ggml_backend_meta_simple_tensor_container & stc,
        ggml_tensor * tensor,
        int stc_slot = -1,
        bool is_fresh = false,
        const meta_simple_tensor_array ** out_vec = nullptr) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    GGML_ASSERT(n_simple_bufs <= GGML_BACKEND_META_MAX_DEVICES);
    const bool fast_init = ggml_backend_meta_fast_init();
    const bool set_name  = !fast_init || stc_slot < 0 || buf_ctx->debug != 0 || ggml_backend_meta_set_compute_names();

    if (fast_init && stc_slot >= 0 && stc.cache_reserve_hint > 0) {
        const size_t hint = stc.cache_reserve_hint;
        if (stc.simple_tensors.bucket_count() < hint) {
            stc.simple_tensors.reserve(hint);
        }
        if (stc.split_state_cache[0].bucket_count() < hint) {
            stc.split_state_cache[0].reserve(hint);
        }
        if (stc.split_state_cache[1].bucket_count() < hint) {
            stc.split_state_cache[1].reserve(hint);
        }
        stc.cache_reserve_hint = 0;
    }

    // Drop any stale memoized split state if a tensor address is reused in this slot without a reset/rotation.
    if (!fast_init || stc.ss_has_uncommitted ||
            (!is_fresh && !stc.simple_tensors.empty() && stc.simple_tensors.find(tensor) != stc.simple_tensors.end())) {
        stc.split_state_cache[0].erase(tensor);
        stc.split_state_cache[1].erase(tensor);
    }

    // Hoist view_src and src[i] container + simple-tensor lookups outside the per-device loop and split-state queries.
    const bool is_meta_view_src = (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer));
    ggml_backend_meta_simple_tensor_container * view_src_stc = nullptr;
    const meta_simple_tensor_array * view_src_vec = nullptr;
    if (is_meta_view_src) {
        auto * vs_bctx = (ggml_backend_meta_buffer_context *) tensor->view_src->buffer->context;
        vs_bctx->find_simple_entry(tensor->view_src, &view_src_stc, &view_src_vec);
    }

    ggml_backend_meta_simple_tensor_container * src_stcs[GGML_MAX_SRC] = {};
    const meta_simple_tensor_array * src_vecs[GGML_MAX_SRC] = {};
    bool src_is_meta[GGML_MAX_SRC] = {};
    bool src_is_self[GGML_MAX_SRC] = {};
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        ggml_tensor * src = tensor->src[i];
        if (src == tensor) {
            src_is_self[i] = true;
        } else if (src != nullptr && ggml_backend_buffer_is_meta(src->buffer)) {
            src_is_meta[i] = true;
            auto * src_bctx = (ggml_backend_meta_buffer_context *) src->buffer->context;
            src_bctx->find_simple_entry(src, &src_stcs[i], &src_vecs[i]);
        }
    }

    const meta_ss_holder split_state = ggml_backend_meta_get_split_state_h(
        stc, tensor, /*assume_sync =*/ true, nullptr, false, src_stcs, view_src_stc);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.c.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.c.n_segments <= 16);

    int split_dim = split_state.c.axis;

    bool split_internal_offset = false;
    if (is_meta_view_src && tensor->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
        GGML_ASSERT(tensor->ne[split_dim] != 0);
        const int split_dim_view_src = view_src_stc != nullptr
            ? ggml_backend_meta_get_split_axis_in(*view_src_stc, tensor->view_src, /*assume_sync =*/ true)
            : ggml_backend_meta_get_split_axis(tensor->view_src, /*assume_sync =*/ true);
        GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

        // The offset can be internal to the data split, in those cases the view offset should not be scaled.
        // If however, the offset is larger than the data split then it needs to be scaled proportionally.
        split_internal_offset = tensor->view_offs <= tensor->view_src->nb[split_dim_view_src];
        if (!split_internal_offset) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                    split_internal_offset = true;
                    break;
                }
            }
        }
    }

    meta_ss_holder mul_mat_ss0;
    bool slice_src1_axis0 = false;
    if (tensor->op == GGML_OP_MUL_MAT &&
            tensor->src[0] != nullptr && tensor->src[1] != nullptr &&
            (src_is_meta[0] || src_is_self[0]) &&
            (src_is_meta[1] || src_is_self[1]) &&
            tensor->src[1]->type == GGML_TYPE_F32 &&
            tensor->src[1]->nb[0] == sizeof(float)) {
        mul_mat_ss0 = src_stcs[0] != nullptr
            ? ggml_backend_meta_get_split_state_h(*src_stcs[0], tensor->src[0], /*assume_sync =*/ true)
            : ggml_backend_meta_get_split_state_h(tensor->src[0], /*assume_sync =*/ true);
        const meta_ss_holder ss1 = src_stcs[1] != nullptr
            ? ggml_backend_meta_get_split_state_h(*src_stcs[1], tensor->src[1], /*assume_sync =*/ true)
            : ggml_backend_meta_get_split_state_h(tensor->src[1], /*assume_sync =*/ true);
        if (mul_mat_ss0.c.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                ss1.c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                mul_mat_ss0.c.n_segments == 1 && mul_mat_ss0.nr0() == 1) {
            slice_src1_axis0 = true;
        }
    }
    int64_t src1_col_off = 0;
    bool added_src1_view = false;

    meta_simple_tensor_array simple_tensors = {};
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = split_state.ne_sum(n_simple_bufs, j);
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne0(j) == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags  = tensor->flags;
        t_ij->buffer = simple_buf;

        if (fast_init && ggml_backend_buffer_is_phantom(simple_buf)) {
            if (simple_buf != nullptr) {
                t_ij->data = ggml_backend_buffer_get_base(simple_buf);
            }
            if (slice_src1_axis0 && (src_is_self[1] || (src_vecs[1] != nullptr && (*src_vecs[1])[j] != nullptr))) {
                src1_col_off += mul_mat_ss0.ne0(j);
            }
            simple_tensors[j] = t_ij;
            continue;
        }

        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (tensor->op == GGML_OP_PAD && tensor->op_params[9] == 0x33383445) {
            t_ij->op_params[0] = (j % 2 == 0) ? 0 : 128;
            t_ij->op_params[1] = (j % 2 == 0) ? 128 : 0;
        }
        if (set_name) {
            ggml_set_name(t_ij, tensor->name);
        }
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (is_meta_view_src) {
            t_ij->view_src = view_src_vec != nullptr ? (*view_src_vec)[j] : nullptr;
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS && !split_internal_offset) {
                t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (is_meta_view_src && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (src_is_self[i]) {
                t_ij->src[i] = t_ij;
            } else if (src_is_meta[i]) {
                t_ij->src[i] = src_vecs[i] != nullptr ? (*src_vecs[i])[j] : nullptr;
            } else {
                t_ij->src[i] = tensor->src[i];
            }
            if (slice_src1_axis0 && i == 1 && t_ij->src[1] != nullptr) {
                const int64_t ne0_j = mul_mat_ss0.ne0(j);
                if (ne0_j > 0) {
                    ggml_tensor * src1_orig = t_ij->src[1];
                    GGML_ASSERT(src1_orig->type == GGML_TYPE_F32 && src1_orig->nb[0] == sizeof(float));
                    GGML_ASSERT(src1_col_off % 4 == 0 && ne0_j % 4 == 0);
                    const size_t src1_off = (size_t) src1_col_off * src1_orig->nb[0];
                    int64_t view_ne[GGML_MAX_DIMS] = { ne0_j, src1_orig->ne[1], src1_orig->ne[2], src1_orig->ne[3] };
                    ggml_tensor * src1_view = ggml_new_tensor(simple_ctx, src1_orig->type, GGML_MAX_DIMS, view_ne);
                    added_src1_view = true;
                    src1_view->op = GGML_OP_VIEW;
                    for (int d = 0; d < GGML_MAX_DIMS; d++) {
                        src1_view->nb[d] = src1_orig->nb[d];
                    }
                    src1_view->view_src  = src1_orig;
                    src1_view->view_offs = src1_off;
                    src1_view->src[0]    = src1_orig;
                    src1_view->buffer    = src1_orig->buffer;
                    src1_view->data      = src1_orig->data ? (char *) src1_orig->data + src1_off : nullptr;
                    if (set_name) {
                        ggml_set_name(src1_view, src1_orig->name);
                    }
                    if (src1_view->buffer != nullptr) {
                        ggml_backend_buffer_init_tensor(src1_view->buffer, src1_view);
                    } else {
                        src1_view->extra = src1_orig->extra;
                    }
                    t_ij->src[1] = src1_view;
                }
                src1_col_off += ne0_j;
            }
        }

        simple_tensors[j] = t_ij;
    }

    if (split_state.c.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne0(j) == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (!src_is_meta[i] && !src_is_self[i]) {
            continue;
        }

        if (fast_init && !src_is_self[i] && src_vecs[i] != nullptr) {
            const ggml_tensor * src = tensor->src[i];
            const bool src_is_empty = src->ne[0] == 0 || src->ne[1] == 0 || src->ne[2] == 0 || src->ne[3] == 0;
            if (!src_is_empty) {
                const auto & svec = *src_vecs[i];
                for (size_t j = 0; j < n_simple_bufs; j++) {
                    const ggml_tensor * sj = svec[j];
                    if (sj != nullptr && (sj->ne[0] == 0 || sj->ne[1] == 0 || sj->ne[2] == 0 || sj->ne[3] == 0)) {
                        simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                }
                continue;
            }
        }

        const meta_ss_holder src_ss_local = src_is_self[i]
            ? meta_ss_holder{}
            : (src_stcs[i] != nullptr
                ? ggml_backend_meta_get_split_state_h(*src_stcs[i], tensor->src[i], /*assume_sync =*/ true)
                : ggml_backend_meta_get_split_state_h(tensor->src[i], /*assume_sync =*/ true));
        const meta_ss_holder & split_state_src = src_is_self[i] ? split_state : src_ss_local;
        if (split_state_src.c.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne0(j) == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.c.axis < 0 || split_state_src.c.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state_src.ne_sum(n_simple_bufs, j) == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    if (tensor->extra != nullptr) {
        // - ggml_tensor::extra can hold arbitrary data
        // - the CUDA backend stores a pointer to a scratch tensor
        // - this is NOT the case in general so casting ggml_tensor::extra is also not valid in general
        // - however, because stc.simple_tensors only uses valid pointers as keys this is safe to do here
        auto it = stc.simple_tensors.find((const ggml_tensor *) tensor->extra);
        if (it != stc.simple_tensors.end()) {
            const ggml_tensor * extra_meta = (const ggml_tensor *) tensor->extra;
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (simple_tensors[j]->extra == nullptr) {
                    simple_tensors[j]->extra = it->second[j];
                    if (extra_meta->extra == tensor && it->second[j]->extra == nullptr) {
                        it->second[j]->extra = simple_tensors[j];
                    }
                }
            }
        }
    }

    auto & dst_arr = stc.simple_tensors[tensor];
    dst_arr = simple_tensors;
    if (out_vec != nullptr) {
        *out_vec = &dst_arr;
    }
    if (stc_slot >= 0) {
        buf_ctx->stc_nonempty_mask |= (1ull << stc_slot);
        const size_t step = GGML_PAD(ggml_tensor_overhead(), GGML_MEM_ALIGN);
        const size_t used_delta = added_src1_view ? 2 * step : step;
        stc.min_free_bytes = stc.min_free_bytes > used_delta ? stc.min_free_bytes - used_delta : 0;
    }

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    const bool is_static = !buf_ctx->stc_static.simple_tensors.empty() &&
        (buf_ctx->stc_static.simple_tensors.find(tensor) != buf_ctx->stc_static.simple_tensors.end());
    if (!is_static) {
        ggml_backend_meta_simple_tensor_container & cur = buf_ctx->ensure_stc_slot(buf_ctx->stc_compute_index);
        const size_t overhead = 3 * ggml_tensor_overhead();
        bool need_rotate = false;
        if (ggml_backend_meta_fast_init()) {
            need_rotate = !cur.ctxs.empty() && cur.min_free_bytes < overhead;
        } else {
            for (size_t j = 0; j < cur.ctxs.size(); j++) {
                if (ggml_used_mem(cur.ctxs[j].get()) + overhead > ggml_get_mem_size(cur.ctxs[j].get())) {
                    need_rotate = true;
                    break;
                }
            }
        }
        if (need_rotate) {
            const int next_slot = (buf_ctx->stc_compute_index + 1) % ggml_backend_meta_buffer_context::META_STC_SLOTS;
            buf_ctx->clear_stc_slot(next_slot);
            buf_ctx->stc_compute_index_next = next_slot;
            buf_ctx->stc_compute_index      = next_slot;
        }
    }
    ggml_backend_meta_simple_tensor_container & stc =
        is_static
            ? buf_ctx->stc_static
            : buf_ctx->ensure_stc_slot(buf_ctx->stc_compute_index);
    return ggml_backend_meta_buffer_init_tensor_impl(stc, tensor, is_static ? -1 : buf_ctx->stc_compute_index);
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                if (ggml_backend_buffer_is_phantom(simple_tensor->buffer)) {
                    offset_j += chunk_size_j;
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                if (ggml_backend_buffer_is_phantom(simple_tensor->buffer)) {
                    offset_j += chunk_size_j;
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            size_t src_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ggml_backend_buffer_is_phantom(ggml_backend_meta_buffer_simple_buffer(buffer, j))) {
                    src_j = j;
                    break;
                }
            }
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, src_j);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_static.split_state_cache[0].clear();
    buf_ctx->stc_static.split_state_cache[1].clear();
    buf_ctx->stc_static.split_state_overflow.clear();
    buf_ctx->stc_static.ss_has_uncommitted = false;
    for (int i = 0; i < ggml_backend_meta_buffer_context::META_STC_SLOTS; i++) {
        buf_ctx->stc_compute[i].split_state_cache[0].clear();
        buf_ctx->stc_compute[i].split_state_cache[1].clear();
        buf_ctx->stc_compute[i].split_state_overflow.clear();
        buf_ctx->stc_compute[i].ss_has_uncommitted = false;
    }
    buf_ctx->split_state_cache.clear();
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 65536*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        GGML_ASSERT(bufs.back() != nullptr);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params, n_simple_bufts, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
    {
        std::lock_guard<std::mutex> lock(g_meta_live_bufs_mu);
        g_meta_live_bufs.insert(meta_buf);
    }
    return meta_buf;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 64; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 512; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params_compute, n_simple_bufts, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    {
        std::lock_guard<std::mutex> lock(g_meta_live_bufs_mu);
        g_meta_live_bufs.insert(meta_buf);
    }
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        GGML_ASSERT(meta_buf_ctx->bufs[i]);
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

struct ggml_backend_meta_context {
    static constexpr size_t META_GRAPH_CACHE_MAX = 64;
    typedef void (*ggml_backend_rpc_cork_t)(ggml_backend_t);

    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct buf_dep {
        ggml_backend_buffer_t buf    = nullptr;
        uint64_t              buf_id = 0;
        int                   slot   = -1; // -1 = stc_static, >= 0 = stc_compute[slot]
        uint64_t              gen    = 0;
    };
    struct cached_graph {
        uint64_t      uid        = 0;
        uint64_t      last_use   = 0;
        int           n_nodes    = 0;
        int           n_leafs    = 0;
        ggml_tensor * first_node = nullptr;
        ggml_tensor * last_node  = nullptr;
        bool          has_grads  = false;

        ggml_context_ptr                        ctx;
        std::vector<std::vector<cgraph_config>> backend_cgraphs;
        std::vector<std::vector<ggml_tensor *>> backend_nodes;
        std::vector<ggml_cgraph *>              cgraphs_aux;
        std::vector<ggml_tensor *>              nodes_aux;
        std::vector<buf_dep>                    buf_deps;
        int    max_nnodes    = 0;
        size_t max_subgraphs = 0;
        size_t n_subgraphs   = 0;
        void *   k3_exec[2]        = { nullptr, nullptr };
        uint32_t k3_ar_count       = 0;
        uint32_t k3_sg_calls       = 0;
        int8_t   k3_sg_state       = 0; // 0=unchecked, 1=eligible, -1=ineligible
        uint64_t k3_graph_epoch[2] = { 0, 0 };
        std::vector<uint8_t> sg_overlap_ar;
        std::vector<size_t>  sg_cap;
        std::vector<ggml_tensor *> dist_argmax_nodes;
        bool has_dist_argmax = false;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                                  name;
    std::vector<backend_config>                  backend_configs;
    std::unordered_map<uint64_t, cached_graph>   graph_cache;
    cached_graph                                 scratch_graph;
    size_t                                       n_reduce_steps;
    size_t                                       max_tmp_size        = 0;
    uint64_t                                     use_clock           = 0;
    bool                                         graph_cache_enabled = true;

    void *                               comm_ctx       = nullptr;
    size_t                               comm_owner_idx = 0;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    int                                  k3_rank        = -1;
    int  (*k3_rank_fn)(void *)                                                                                                 = nullptr;
    bool (*k3_gather_topk_fn)(void *, int, int, const int32_t *, const float *, const int32_t *, int32_t *, float *, int32_t *) = nullptr;
    bool (*k3_allgather_bytes_fn)(void *, const void *, size_t, void *, int)                                                   = nullptr;
    bool (*k3_broadcast_bytes_fn)(void *, void *, size_t, int)                                                                 = nullptr;
    bool (*k3_barrier_fn)(void *)                                                                                              = nullptr;
    bool (*k3_sg_check_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **)                     = nullptr;
    bool (*k3_sg_eval_eager_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **)                = nullptr;
    bool (*k3_sg_capture_launch_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **, void **, void **, uint32_t *, uint64_t *, uint64_t *) = nullptr;
    int  (*k3_sg_replay_fn)(void *, void *, void *, uint32_t, uint64_t, uint64_t)                                              = nullptr;
    void (*k3_sg_destroy_fn)(void *, void *, void *)                                                                           = nullptr;
    bool (*tp2_sg_check_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **)                    = nullptr;
    bool (*tp2_sg_eval_eager_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **)               = nullptr;
    bool (*tp2_sg_capture_launch_fn)(void *, ggml_cgraph **, ggml_cgraph **, size_t, ggml_tensor **, ggml_tensor **, void **, void **, uint32_t *, uint64_t *, uint64_t *) = nullptr;
    int  (*tp2_sg_replay_fn)(void *, void *, void *, uint32_t, uint64_t, uint64_t)                                             = nullptr;
    void (*tp2_sg_destroy_fn)(void *, void *, void *)                                                                          = nullptr;
    size_t (*k3_small_max_bytes_fn)(void *)                                                                                    = nullptr;
    bool (*k3_eval_eager_pair_fn)(void *, ggml_cgraph *, ggml_cgraph *)                                                        = nullptr;
    bool (*k3_eval_eager_pair_ex_fn)(void *, ggml_cgraph *, ggml_cgraph *, bool (*)(void *), void *)                           = nullptr;
    bool (*k3_large_submit_fn)(void *, ggml_tensor *, ggml_tensor *, void *, size_t)                                           = nullptr;
    bool (*k3_large_wait_fn)(void *, void *)                                                                                   = nullptr;
    void (*meta_graph_optimize_fn)(struct ggml_cgraph *, struct ggml_backend_graph_optimize_params *) = nullptr;
    std::vector<ggml_backend_rpc_cork_t> cork_fns;
    std::vector<ggml_backend_rpc_cork_t> uncork_fns;
    uint64_t                             ar_stats_calls = 0;

    // The readback of a vocabulary-sharded ARGMAX (ggml_backend_meta_get_tensor_async): the shards' packed keys go
    // asynchronously to pinned memory and are reduced to token ids when the backend is synchronized.
    struct argmax_readback {
        int32_t *            ids;
        size_t               n_rows;
        size_t               off;   // of the keys in argmax_scratch, n_backends*n_rows of them
        std::vector<int64_t> ne;    // the shards' widths (0 = no shard on that backend)
    };
    std::vector<argmax_readback> argmax_pending;
    ggml_backend_buffer_t        argmax_scratch      = nullptr; // pinned
    size_t                       argmax_scratch_size = 0;
    size_t                       argmax_scratch_used = 0;

    // The readback of a per-shard TOP_K over a sharded row: the shards' indices are local, the shard's column
    // offset is added once the data is in (at the synchronize).
    struct topk_readback {
        int32_t *            ids;
        std::vector<int64_t> n;      // per shard: entries
        std::vector<int64_t> offset; // per shard: the first column of the shard in the row
    };
    std::vector<topk_readback> topk_pending;

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const char * env_cache = getenv("GGML_META_GRAPH_CACHE");
        graph_cache_enabled = (env_cache == nullptr) || (atoi(env_cache) != 0);

        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        for (size_t i = 0; i < n_devs; i++) {
            if (!ggml_backend_is_phantom(simple_backends[i])) {
                comm_owner_idx = i;
                break;
            }
        }
        if (comm_owner_idx < n_devs && !ggml_backend_is_phantom(simple_backends[comm_owner_idx])) {
            ggml_backend_reg_t owner_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[comm_owner_idx]));
            meta_graph_optimize_fn = owner_reg
                ? (decltype(meta_graph_optimize_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_cuda_meta_graph_optimize")
                : nullptr;
        }
        if (n_devs > 1 && comm_owner_idx < n_devs) {
            ggml_backend_reg_t owner_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[comm_owner_idx]));
            ggml_backend_comm_init_t comm_init = owner_reg
                ? (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_init")
                : nullptr;
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
            if (comm_ctx != nullptr) {
                comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                    ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_allreduce_tensor");
                GGML_ASSERT(comm_allreduce != nullptr);
                k3_rank_fn            = (decltype(k3_rank_fn))            ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_rank");
                k3_gather_topk_fn     = (decltype(k3_gather_topk_fn))     ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_gather_topk");
                k3_allgather_bytes_fn = (decltype(k3_allgather_bytes_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_allgather_bytes");
                k3_broadcast_bytes_fn = (decltype(k3_broadcast_bytes_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_broadcast_bytes");
                k3_barrier_fn         = (decltype(k3_barrier_fn))         ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_barrier");
                k3_sg_check_fn          = (decltype(k3_sg_check_fn))          ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_sg_check");
                k3_sg_eval_eager_fn     = (decltype(k3_sg_eval_eager_fn))     ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_sg_eval_eager");
                k3_sg_capture_launch_fn = (decltype(k3_sg_capture_launch_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_sg_capture_launch");
                k3_sg_replay_fn         = (decltype(k3_sg_replay_fn))         ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_sg_replay");
                k3_sg_destroy_fn        = (decltype(k3_sg_destroy_fn))        ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_sg_destroy");
                tp2_sg_check_fn          = (decltype(tp2_sg_check_fn))          ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_tp2_sg_check");
                tp2_sg_eval_eager_fn     = (decltype(tp2_sg_eval_eager_fn))     ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_tp2_sg_eval_eager");
                tp2_sg_capture_launch_fn = (decltype(tp2_sg_capture_launch_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_tp2_sg_capture_launch");
                tp2_sg_replay_fn         = (decltype(tp2_sg_replay_fn))         ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_tp2_sg_replay");
                tp2_sg_destroy_fn        = (decltype(tp2_sg_destroy_fn))        ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_tp2_sg_destroy");
                k3_small_max_bytes_fn   = (decltype(k3_small_max_bytes_fn))   ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_small_max_bytes");
                k3_eval_eager_pair_fn   = (decltype(k3_eval_eager_pair_fn))   ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_eval_eager_pair");
                k3_eval_eager_pair_ex_fn = (decltype(k3_eval_eager_pair_ex_fn)) ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_eval_eager_pair_ex");
                k3_large_submit_fn      = (decltype(k3_large_submit_fn))      ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_large_submit");
                k3_large_wait_fn        = (decltype(k3_large_wait_fn))        ggml_backend_reg_get_proc_address(owner_reg, "ggml_backend_comm_k3_large_wait");
                if (k3_rank_fn != nullptr) {
                    k3_rank = k3_rank_fn(comm_ctx);
                }
            }
        }
        cork_fns.resize(n_devs, nullptr);
        uncork_fns.resize(n_devs, nullptr);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
            if (reg != nullptr) {
                cork_fns[i]   = (ggml_backend_rpc_cork_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_cork");
                uncork_fns[i] = (ggml_backend_rpc_cork_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_uncork");
            }
        }
    }

    void destroy_k3_sg(cached_graph & cg) {
        if ((cg.k3_exec[0] != nullptr || cg.k3_exec[1] != nullptr) && comm_ctx != nullptr) {
            if (k3_rank >= 0 && k3_sg_destroy_fn != nullptr) {
                k3_sg_destroy_fn(comm_ctx, cg.k3_exec[0], cg.k3_exec[1]);
            } else if (k3_rank < 0 && tp2_sg_destroy_fn != nullptr) {
                tp2_sg_destroy_fn(comm_ctx, cg.k3_exec[0], cg.k3_exec[1]);
            }
        }
        cg.k3_exec[0]        = nullptr;
        cg.k3_exec[1]        = nullptr;
        cg.k3_ar_count       = 0;
        cg.k3_sg_calls       = 0;
        cg.k3_sg_state       = 0;
        cg.k3_graph_epoch[0] = 0;
        cg.k3_graph_epoch[1] = 0;
    }

    ~ggml_backend_meta_context() {
        for (auto & kv : graph_cache) {
            destroy_k3_sg(kv.second);
        }
        destroy_k3_sg(scratch_graph);
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[comm_owner_idx].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        if (argmax_scratch != nullptr) {
            ggml_backend_buffer_free(argmax_scratch);
            argmax_scratch = nullptr;
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                if (ggml_backend_buffer_is_phantom(simple_tensor->buffer)) {
                    offset_j += chunk_size_j;
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            ggml_backend_synchronize(backend);
            ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        } break;
        default: {
            GGML_ABORT("ggml_backend_meta_set_tensor_async: unsupported split axis %d (%s) for tensor %s",
                (int) split_state.axis, ggml_backend_meta_split_axis_name(split_state.axis), tensor->name);
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend);

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    // Packed max/location ARGMAX over a vocabulary sharded on axis 0 (or axis 1 when ne[1] == 1):
    // read the per-shard I64 keys and reduce them on synchronize.
    if (tensor->op == GGML_OP_ARGMAX && tensor->type == GGML_TYPE_I64 &&
            tensor->src[0] != nullptr && ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
        const ggml_backend_meta_split_state src_ss =
            ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ false);
        if (src_ss.axis == GGML_BACKEND_SPLIT_AXIS_0 ||
                (src_ss.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->src[0]->ne[1] == 1)) {
            GGML_ASSERT(src_ss.n_segments == 1 && src_ss.nr[0] == 1);

            const size_t n_rows = ggml_nelements(tensor);
            GGML_ASSERT(size == n_rows*sizeof(int32_t));

            ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
            const size_t need = n_backends*n_rows*sizeof(uint64_t);
            if (backend_ctx->argmax_scratch == nullptr || backend_ctx->argmax_scratch_used + need > backend_ctx->argmax_scratch_size) {
                if (!backend_ctx->argmax_pending.empty()) {
                    ggml_backend_meta_synchronize(backend);
                }
                if (backend_ctx->argmax_scratch == nullptr || need > backend_ctx->argmax_scratch_size) {
                    if (backend_ctx->argmax_scratch != nullptr) {
                        ggml_backend_buffer_free(backend_ctx->argmax_scratch);
                    }
                    ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, 0));
                    ggml_backend_buffer_type_t buft = dev != nullptr ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
                    if (buft == nullptr) {
                        buft = ggml_backend_cpu_buffer_type();
                    }
                    backend_ctx->argmax_scratch_size = std::max<size_t>(need, 64*1024);
                    backend_ctx->argmax_scratch      = ggml_backend_buft_alloc_buffer(buft, backend_ctx->argmax_scratch_size);
                    GGML_ASSERT(backend_ctx->argmax_scratch != nullptr);
                }
                backend_ctx->argmax_scratch_used = 0;
            }
            ggml_backend_meta_context::argmax_readback rb;
            rb.ids    = (int32_t *) data;
            rb.n_rows = n_rows;
            rb.off    = backend_ctx->argmax_scratch_used;
            rb.ne.assign(src_ss.ne, src_ss.ne + n_backends);
            backend_ctx->argmax_scratch_used += need;
            uint64_t * keys = (uint64_t *) ((char *) ggml_backend_buffer_get_base(backend_ctx->argmax_scratch) + rb.off);
            for (size_t j = 0; j < n_backends; ++j) {
                if (src_ss.ne[j] == 0) {
                    continue;
                }
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                if (ggml_backend_buffer_is_phantom(simple_tensor->buffer)) {
                    rb.ne[j] = 0;
                    continue;
                }
                ggml_backend_tensor_get_async(simple_backend, simple_tensor, keys + j*n_rows, 0, n_rows*sizeof(uint64_t));
            }
            backend_ctx->argmax_pending.push_back(std::move(rb));
            return;
        }
    }

    // A per-shard TOP_K (handle_per_row): the indices of every shard are local to it, fixed up once they are in.
    if (tensor->op == GGML_OP_TOP_K && tensor->type == GGML_TYPE_I32 && strncmp(tensor->name, "preselect_ids", 13) == 0 &&
            split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
            tensor->src[0] != nullptr && ggml_backend_buffer_is_meta(tensor->src[0]->buffer) && ggml_nelements(tensor) == tensor->ne[0]) {
        const ggml_backend_meta_split_state src_ss = ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ false);
        size_t n_shards = 0;
        for (size_t j = 0; j < n_backends; ++j) {
            n_shards += src_ss.ne[j] > 0 ? 1 : 0;
        }
        if (src_ss.axis == GGML_BACKEND_SPLIT_AXIS_0 && n_shards > 1) {
            ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
            ggml_backend_meta_context::topk_readback rb;
            rb.ids = (int32_t *) data;
            int64_t col = 0;
            for (size_t j = 0; j < n_backends; ++j) {
                rb.n.push_back(split_state.ne[j]);
                rb.offset.push_back(col);
                col += src_ss.ne[j];
            }
            backend_ctx->topk_pending.push_back(std::move(rb));
        }
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            const int64_t n_rows  = i_stop - i_start;
            auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
            if (backend_ctx->k3_rank >= 0 && n_backends == 6 && backend_ctx->k3_allgather_bytes_fn != nullptr) {
                if (n_rows <= 0) {
                    break;
                }
                size_t chunk_sz[6] = {};
                for (size_t j = 0; j < 6; j++) {
                    chunk_sz[j] = ggml_backend_meta_buffer_simple_tensor(tensor, j)->nb[split_state.axis + 1];
                }
                size_t node_col_b[3]   = {};
                size_t node_col_off[3] = {};
                size_t max_node_col_b  = 0;
                for (int r = 0; r < 3; r++) {
                    node_col_b[r]   = chunk_sz[2 * r] + chunk_sz[2 * r + 1];
                    node_col_off[r] = (r == 0) ? 0 : node_col_off[r - 1] + node_col_b[r - 1];
                    max_node_col_b  = std::max(max_node_col_b, node_col_b[r]);
                }
                GGML_ASSERT(node_col_off[2] + node_col_b[2] == chunk_size_full);
                const size_t max_node_bytes = max_node_col_b * (size_t) n_rows;
                if (max_node_bytes == 0) {
                    break;
                }
                std::vector<uint8_t> send_buf(max_node_bytes, 0);
                const int r = backend_ctx->k3_rank;
                const size_t j0 = (size_t) (2 * r);
                const size_t j1 = (size_t) (2 * r + 1);
                ggml_backend_t b0 = ggml_backend_meta_simple_backend(backend, j0);
                ggml_backend_t b1 = ggml_backend_meta_simple_backend(backend, j1);
                if (chunk_sz[j0] > 0) {
                    ggml_backend_tensor_get_2d_async(b0, ggml_backend_meta_buffer_simple_tensor(tensor, j0),
                        send_buf.data(), i_start * chunk_sz[j0], chunk_sz[j0],
                        n_rows, chunk_sz[j0], node_col_b[r]);
                }
                if (chunk_sz[j1] > 0) {
                    ggml_backend_tensor_get_2d_async(b1, ggml_backend_meta_buffer_simple_tensor(tensor, j1),
                        send_buf.data() + chunk_sz[j0], i_start * chunk_sz[j1], chunk_sz[j1],
                        n_rows, chunk_sz[j1], node_col_b[r]);
                }
                ggml_backend_synchronize(b0);
                ggml_backend_synchronize(b1);

                std::vector<uint8_t> recv_buf(3 * max_node_bytes);
                if (!backend_ctx->k3_allgather_bytes_fn(backend_ctx->comm_ctx, send_buf.data(), max_node_bytes, recv_buf.data(), -1)) {
                    GGML_ABORT("K3 allgather_bytes failed in ggml_backend_meta_get_tensor_async");
                }
                for (int rr = 0; rr < 3; rr++) {
                    if (node_col_b[rr] == 0) {
                        continue;
                    }
                    const uint8_t * src_r = recv_buf.data() + (size_t) rr * max_node_bytes;
                    for (int64_t row = 0; row < n_rows; row++) {
                        memcpy((char *) data + (size_t) row * chunk_size_full + node_col_off[rr],
                               src_r + (size_t) row * node_col_b[rr], node_col_b[rr]);
                    }
                }
                break;
            }
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                if (ggml_backend_buffer_is_phantom(simple_tensor->buffer)) {
                    offset_j += chunk_size_j;
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
            const size_t src_j = backend_ctx->comm_owner_idx;
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, src_j);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, src_j);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
    // The sharded ARGMAX readbacks are in: reduce them.
    for (const auto & rb : backend_ctx->argmax_pending) {
        const uint64_t * keys = (const uint64_t *) ((const char *) ggml_backend_buffer_get_base(backend_ctx->argmax_scratch) + rb.off);
        for (size_t row = 0; row < rb.n_rows; ++row) {
            uint32_t best_score = 0;
            uint32_t best_id    = UINT32_MAX;
            uint32_t col_offset = 0;
            for (size_t j = 0; j < n_backends; ++j) {
                if (rb.ne[j] == 0) {
                    continue;
                }
                const uint64_t key      = keys[j*rb.n_rows + row];
                const uint32_t score    = uint32_t(key >> 32);
                const uint32_t local_id = ~uint32_t(key);
                GGML_ASSERT(local_id < (uint32_t) rb.ne[j]);
                const uint32_t global_id = col_offset + local_id;
                if (score > best_score || (score == best_score && global_id < best_id)) {
                    best_score = score;
                    best_id    = global_id;
                }
                col_offset += (uint32_t) rb.ne[j];
            }
            GGML_ASSERT(best_id != UINT32_MAX);
            rb.ids[row] = (int32_t) best_id;
        }
    }
    backend_ctx->argmax_pending.clear();
    backend_ctx->argmax_scratch_used = 0;
    // The per-shard top-k lists are in: their indices become columns of the row.
    for (const auto & rb : backend_ctx->topk_pending) {
        int64_t pos = 0;
        for (size_t j = 0; j < rb.n.size(); ++j) {
            for (int64_t i = 0; i < rb.n[j]; ++i) {
                rb.ids[pos + i] += (int32_t) rb.offset[j];
            }
            pos += rb.n[j];
        }
    }
    backend_ctx->topk_pending.clear();
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    static const bool w6e_prof = getenv("LLAMA_W6E_PROF") != nullptr && atoi(getenv("LLAMA_W6E_PROF")) != 0;
    const int64_t w6e_t0 = w6e_prof ? ggml_time_us() : 0;
    int64_t w6e_rebuild_us = 0;
    int64_t w6e_eval_us    = 0;
    int64_t w6e_wait_us    = 0;
    int64_t w6e_submit_us  = 0;

    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    const bool is_k3 = backend_ctx->k3_rank >= 0;

    const ggml_tensor * first_node = cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr;
    const ggml_tensor * last_node  = cgraph->n_nodes > 0 ? cgraph->nodes[cgraph->n_nodes - 1] : nullptr;
    const bool has_grads = (cgraph->grads != nullptr);

    auto deps_valid_fast = [&](const ggml_backend_meta_context::cached_graph & cg) -> bool {
        std::lock_guard<std::mutex> lock(g_meta_live_bufs_mu);
        for (const auto & dep : cg.buf_deps) {
            if (g_meta_live_bufs.count(dep.buf) == 0) {
                return false;
            }
            auto * bctx = (ggml_backend_meta_buffer_context *) dep.buf->context;
            if (bctx->buf_id != dep.buf_id) {
                return false;
            }
            if (dep.slot >= 0 && bctx->stc_compute_gen[dep.slot] != dep.gen) {
                return false;
            }
        }
        return true;
    };

    // Multi-graph LRU cache keyed by cgraph->uid (preserves per-backend cgraph_ij UIDs for CUDA graph reuse).
    ggml_backend_meta_context::cached_graph * cg_ptr = nullptr;
    bool needs_rebuild = true;
    if (cgraph->uid != 0 && backend_ctx->graph_cache_enabled) {
        auto it = backend_ctx->graph_cache.find(cgraph->uid);
        if (it != backend_ctx->graph_cache.end() &&
                it->second.n_nodes    == cgraph->n_nodes &&
                it->second.n_leafs    == cgraph->n_leafs &&
                it->second.first_node == first_node &&
                it->second.last_node  == last_node &&
                it->second.has_grads  == has_grads &&
                deps_valid_fast(it->second)) {
            cg_ptr = &it->second;
            cg_ptr->last_use = ++backend_ctx->use_clock;
            needs_rebuild = false;
        } else {
            if (it != backend_ctx->graph_cache.end()) {
                cg_ptr = &it->second;
            } else if (backend_ctx->graph_cache.size() >= ggml_backend_meta_context::META_GRAPH_CACHE_MAX) {
                auto evict_it = backend_ctx->graph_cache.end();
                for (auto cand = backend_ctx->graph_cache.begin(); cand != backend_ctx->graph_cache.end(); ++cand) {
                    const bool cand_has_k3 = cand->second.k3_exec[0] != nullptr && cand->second.k3_exec[1] != nullptr;
                    if (cand_has_k3) {
                        continue;
                    }
                    if (evict_it == backend_ctx->graph_cache.end() || cand->second.last_use < evict_it->second.last_use) {
                        evict_it = cand;
                    }
                }
                if (evict_it == backend_ctx->graph_cache.end()) {
                    evict_it = backend_ctx->graph_cache.begin();
                    for (auto cand = backend_ctx->graph_cache.begin(); cand != backend_ctx->graph_cache.end(); ++cand) {
                        if (cand->second.last_use < evict_it->second.last_use) {
                            evict_it = cand;
                        }
                    }
                }
                ggml_backend_meta_context::cached_graph evicted = std::move(evict_it->second);
                backend_ctx->destroy_k3_sg(evicted);
                backend_ctx->graph_cache.erase(evict_it);
                auto res = backend_ctx->graph_cache.emplace(cgraph->uid, std::move(evicted));
                cg_ptr = &res.first->second;
            } else {
                auto res = backend_ctx->graph_cache.emplace(cgraph->uid, ggml_backend_meta_context::cached_graph{});
                cg_ptr = &res.first->second;
            }
            cg_ptr->last_use = ++backend_ctx->use_clock;
            needs_rebuild = true;
        }
    } else {
        cg_ptr = &backend_ctx->scratch_graph;
        needs_rebuild = true;
    }
    auto & cg = *cg_ptr;

    if (needs_rebuild) {
        const int64_t w6e_rb0 = w6e_prof ? ggml_time_us() : 0;
        // Collect live meta buffers referenced by this graph only on cache miss / rebuild.
        std::vector<ggml_backend_buffer_t> live_bufs;
        live_bufs.reserve(8);
        auto track_buf = [&](ggml_backend_buffer_t buf) {
            if (!ggml_backend_buffer_is_meta(buf)) {
                return;
            }
            for (ggml_backend_buffer_t b : live_bufs) {
                if (b == buf) {
                    return;
                }
            }
            live_bufs.push_back(buf);
        };
        ggml_backend_buffer_t last_buf = nullptr;
        auto track_tensor_bufs = [&](ggml_tensor * t) {
            for (ggml_tensor * cur = t; cur != nullptr; cur = cur->view_src) {
                ggml_backend_buffer_t b = cur->buffer;
                if (b != last_buf) {
                    last_buf = b;
                    track_buf(b);
                }
            }
        };
        for (int i = 0; i < cgraph->n_leafs; i++) {
            track_tensor_bufs(cgraph->leafs[i]);
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * t = cgraph->nodes[i];
            track_tensor_bufs(t);
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (t->src[s] != nullptr) {
                    track_tensor_bufs(t->src[s]);
                }
            }
        }
        backend_ctx->destroy_k3_sg(cg);
        cg.buf_deps.clear();
        cg.buf_deps.reserve(16);
        cg.dist_argmax_nodes.clear();
        cg.has_dist_argmax = false;
        if (cg.backend_nodes.size() != n_backends) {
            cg.backend_nodes.resize(n_backends);
            cg.backend_cgraphs.resize(n_backends);
        }

        if (cgraph->n_nodes > cg.max_nnodes) {
            for (size_t j = 0; j < n_backends; j++) {
                cg.backend_nodes[j].resize(cgraph->n_nodes);
                cg.backend_cgraphs[j].resize(cgraph->n_nodes);
            }
            cg.max_nnodes = cgraph->n_nodes;
        }

        auto is_live_buf = [&](ggml_backend_buffer_t buf) -> bool {
            for (ggml_backend_buffer_t b : live_bufs) {
                if (b == buf) {
                    return true;
                }
            }
            return false;
        };

        for (ggml_backend_buffer_t buf : live_bufs) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            buf_ctx->stc_compute_index_next =
                (buf_ctx->stc_compute_index + 1) % ggml_backend_meta_buffer_context::META_STC_SLOTS;
            buf_ctx->clear_stc_slot(buf_ctx->stc_compute_index_next);
        }

        auto record_dep = [&](ggml_backend_buffer_t buf, int slot) {
            if (!ggml_backend_buffer_is_meta(buf)) {
                return;
            }
            ggml_backend_meta_buffer_context * bctx = (ggml_backend_meta_buffer_context *) buf->context;
            for (const auto & d : cg.buf_deps) {
                if (d.buf == buf && d.slot == slot) {
                    return;
                }
            }
            const uint64_t gen = slot >= 0 ? bctx->stc_compute_gen[slot] : 0;
            cg.buf_deps.push_back({ buf, bctx->buf_id, slot, gen });
        };

        // Recursive recreate + re-link if an external view or source was evicted from the rotating stc_compute ring while its graph remained live.
        std::unordered_set<const ggml_tensor *> visiting;
        std::unordered_map<const ggml_tensor *, std::pair<const meta_simple_tensor_array *, int>> resolved;
        visiting.reserve(256);
        resolved.reserve((size_t) std::max(1, cgraph->n_nodes) * 2);
        auto ensure_simple_tensors = [&](auto && self, ggml_tensor * t, int * out_slot) -> const meta_simple_tensor_array * {
            if (t == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                return nullptr;
            }
            if (auto rit = resolved.find(t); rit != resolved.end()) {
                if (out_slot) {
                    *out_slot = rit->second.second;
                }
                return rit->second.first;
            }
            ggml_backend_meta_buffer_context * bctx = (ggml_backend_meta_buffer_context *) t->buffer->context;
            if (!visiting.insert(t).second) {
                return bctx->find_simple_tensors(t, out_slot);
            }

            const meta_simple_tensor_array * vs_vec = nullptr;
            if (t->view_src != nullptr && ggml_backend_buffer_is_meta(t->view_src->buffer)) {
                int vs_slot = -1;
                vs_vec = self(self, t->view_src, &vs_slot);
                if (!vs_vec) {
                    visiting.erase(t);
                    return nullptr;
                }
                record_dep(t->view_src->buffer, vs_slot);
            }

            const meta_simple_tensor_array * src_vecs[GGML_MAX_SRC] = {};
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                ggml_tensor * src = t->src[s];
                if (src == nullptr || src == t || !ggml_backend_buffer_is_meta(src->buffer)) {
                    continue;
                }
                int s_slot = -1;
                src_vecs[s] = self(self, src, &s_slot);
                if (!src_vecs[s]) {
                    visiting.erase(t);
                    return nullptr;
                }
                record_dep(src->buffer, s_slot);
            }

            int slot = -1;
            const meta_simple_tensor_array * vec = bctx->find_simple_tensors(t, &slot);
            if (vec != nullptr) {
                bool relink_slice_src1 = false;
                meta_ss_holder relink_ss0;
                if (t->op == GGML_OP_MUL_MAT && src_vecs[1] != nullptr &&
                        t->src[0] != nullptr && t->src[1] != nullptr &&
                        ggml_backend_buffer_is_meta(t->src[0]->buffer) &&
                        ggml_backend_buffer_is_meta(t->src[1]->buffer) &&
                        t->src[1]->type == GGML_TYPE_F32 && t->src[1]->nb[0] == sizeof(float)) {
                    relink_ss0 = ggml_backend_meta_get_split_state_h(t->src[0], /*assume_sync =*/ true);
                    const meta_ss_holder relink_ss1 = ggml_backend_meta_get_split_state_h(t->src[1], /*assume_sync =*/ true);
                    relink_slice_src1 = relink_ss0.c.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                        relink_ss1.c.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        relink_ss0.c.n_segments == 1 && relink_ss0.nr0() == 1;
                }
                // Re-link existing simple tensors in case any view_src or src[s] was evicted & recreated!
                for (size_t j = 0; j < n_backends; j++) {
                    if (is_k3 && ggml_backend_is_phantom(backend_ctx->backend_configs[j].backend)) {
                        continue;
                    }
                    ggml_tensor * t_ij = (*vec)[j];
                    if (t_ij == nullptr) {
                        continue;
                    }
                    if (vs_vec != nullptr) {
                        t_ij->view_src = (*vs_vec)[j];
                        if (t_ij->view_src != nullptr) {
                            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
                            if (t_ij->view_src->buffer != nullptr) {
                                t_ij->buffer = t_ij->view_src->buffer;
                            }
                        }
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (src_vecs[s] != nullptr) {
                            if (s == 1 && relink_slice_src1 && relink_ss0.ne0(j) > 0 && t_ij->src[1] != nullptr) {
                                ggml_tensor * src1_view = t_ij->src[1];
                                ggml_tensor * src1_orig = (*src_vecs[1])[j];
                                src1_view->view_src = src1_orig;
                                src1_view->src[0]   = src1_orig;
                                if (src1_orig != nullptr) {
                                    src1_view->data = src1_orig->data ? (char *) src1_orig->data + src1_view->view_offs : nullptr;
                                    if (src1_orig->buffer != nullptr) {
                                        src1_view->buffer = src1_orig->buffer;
                                    }
                                }
                            } else {
                                t_ij->src[s] = (*src_vecs[s])[j];
                            }
                        }
                    }
                }
                visiting.erase(t);
                if (out_slot) {
                    *out_slot = slot;
                }
                record_dep(t->buffer, slot);
                resolved.emplace(t, std::make_pair(vec, slot));
                return vec;
            }

            if (t->view_src == nullptr && t->data == nullptr) {
                visiting.erase(t);
                return nullptr;
            }

            int target_slot = bctx->stc_compute_index;
            if (is_live_buf(t->buffer)) {
                target_slot = bctx->stc_compute_index_next;
                bctx->stc_compute_index = target_slot;
            }
            {
                ggml_backend_meta_simple_tensor_container & cur = bctx->ensure_stc_slot(target_slot);
                const size_t overhead = 3 * ggml_tensor_overhead();
                bool need_rotate = false;
                if (ggml_backend_meta_fast_init()) {
                    need_rotate = !cur.ctxs.empty() && cur.min_free_bytes < overhead;
                } else {
                    for (size_t j = 0; j < cur.ctxs.size(); j++) {
                        if (ggml_used_mem(cur.ctxs[j].get()) + overhead > ggml_get_mem_size(cur.ctxs[j].get())) {
                            need_rotate = true;
                            break;
                        }
                    }
                }
                if (need_rotate) {
                    target_slot = (target_slot + 1) % ggml_backend_meta_buffer_context::META_STC_SLOTS;
                    const bool had_entries = (bctx->stc_nonempty_mask & (1ull << target_slot)) != 0;
                    bctx->clear_stc_slot(target_slot);
                    if (had_entries) {
                        resolved.clear();
                    }
                    bctx->stc_compute_index_next = target_slot;
                    bctx->stc_compute_index      = target_slot;
                }
            }
            const meta_simple_tensor_array * res_vec = nullptr;
            const enum ggml_status rc = ggml_backend_meta_buffer_init_tensor_impl(
                bctx->ensure_stc_slot(target_slot), t, target_slot, /*is_fresh =*/ true, &res_vec);
            visiting.erase(t);
            if (rc != GGML_STATUS_SUCCESS || res_vec == nullptr) {
                return nullptr;
            }
            if (out_slot) {
                *out_slot = target_slot;
            }
            record_dep(t->buffer, target_slot);
            resolved.emplace(t, std::make_pair(res_vec, target_slot));
            return res_vec;
        };

        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        const int64_t w6e_t_init0 = w6e_prof ? ggml_time_us() : 0;
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (!ggml_backend_buffer_is_meta(node->buffer)) {
                // [TAG_META_HOST_VIEWS]
                GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                // keep the node as is, mapping it to a simple tensor is not possible
                for (size_t j = 0; j < n_backends; j++) {
                    cg.backend_nodes[j][i] = node;
                }
                continue;
            }
            int slot = -1;
            const meta_simple_tensor_array * simple_vec = ensure_simple_tensors(ensure_simple_tensors, node, &slot);
            for (size_t j = 0; j < n_backends; j++) {
                cg.backend_nodes[j][i] = simple_vec ? (*simple_vec)[j] : nullptr;
                GGML_ASSERT(cg.backend_nodes[j][i]);
            }
        }

        const int64_t w6e_t_split0 = w6e_prof ? ggml_time_us() : 0;
        {
            static const bool fast_split = []() {
                const char * env = getenv("GGML_META_FAST_SPLIT");
                return env == nullptr || atoi(env) != 0;
            }();
            std::vector<ggml_backend_meta_split_axis> node_axis;
            std::vector<uint8_t> node_host_view;
            std::unordered_map<const ggml_tensor *, ggml_backend_meta_split_axis> axis_map;
            if (fast_split) {
                const int n_nodes = cgraph->n_nodes;
                node_axis.resize(n_nodes);
                node_host_view.resize(n_nodes);
                axis_map.reserve((size_t) std::max(1, n_nodes) * 2);
                for (int idx = 0; idx < n_nodes; idx++) {
                    ggml_tensor * t = cgraph->nodes[idx];
                    const ggml_backend_meta_split_axis ax = ggml_backend_meta_get_split_axis(t, /*assume_sync =*/ false);
                    node_axis[idx] = ax;
                    node_host_view[idx] = (t->view_src != nullptr && t->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(t->view_src->buffer)) ? 1 : 0;
                    axis_map.emplace(t, ax);
                }
            }
            auto get_node_axis = [&](int idx) -> ggml_backend_meta_split_axis {
                return fast_split ? node_axis[idx] : ggml_backend_meta_get_split_state(cgraph->nodes[idx], /*assume_sync =*/ false).axis;
            };
            auto get_tensor_axis = [&](const ggml_tensor * t) -> ggml_backend_meta_split_axis {
                if (!fast_split) {
                    return ggml_backend_meta_get_split_state(t, /*assume_sync =*/ false).axis;
                }
                auto it = axis_map.find(t);
                if (it != axis_map.end()) {
                    return it->second;
                }
                const ggml_backend_meta_split_axis ax = ggml_backend_meta_get_split_axis(t, /*assume_sync =*/ false);
                axis_map.emplace(t, ax);
                return ax;
            };
            auto is_host_view_node = [&](int idx) -> bool {
                if (fast_split) {
                    return node_host_view[idx] != 0;
                }
                ggml_tensor * t = cgraph->nodes[idx];
                return t->view_src != nullptr && t->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(t->view_src->buffer);
            };

            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (get_node_axis(id+1) != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (get_tensor_axis(next->src[s]) != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                get_tensor_axis(next->src[1]) == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            get_tensor_axis(next->src[1]) == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            get_tensor_axis(next->src[2]) == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (is_host_view_node(id)) {
                        continue;
                    }
                    if (get_node_axis(id) != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    const ggml_backend_meta_split_axis sum_axis = get_node_axis(i_other_delayed + 1);
                    const bool is_pair_match =
                        (sum->src[0] == node && sum->src[1] == other) ||
                        (sum->src[0] == other && sum->src[1] == node);
                    const bool is_add_merge =
                        sum->op == GGML_OP_ADD &&
                        ggml_are_same_shape(node, other) && node->type == other->type && sum->type == node->type &&
                        is_pair_match &&
                        sum_axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                    const bool is_concat_merge =
                        sum->op == GGML_OP_CONCAT &&
                        ggml_get_op_params_i32(sum, 0) == 0 &&
                        node->ne[1] == other->ne[1] && node->ne[2] == other->ne[2] && node->ne[3] == other->ne[3] &&
                        node->type == other->type && sum->type == node->type &&
                        is_pair_match &&
                        (sum_axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || sum_axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL);
                    if (!is_add_merge && !is_concat_merge) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        const bool compute       = cg.backend_nodes[j][i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = cg.backend_nodes[j][i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_host_view_node(i)) {
                    continue;
                }
                const bool is_dist_argmax = (node->op == GGML_OP_ARGMAX &&
                        node->type == GGML_TYPE_I32 &&
                        node->src[0] != nullptr &&
                        ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ false).axis == GGML_BACKEND_SPLIT_AXIS_0);
                if (is_dist_argmax) {
                    cg.has_dist_argmax = true;
                    for (size_t j = 0; j < n_backends; j++) {
                        cg.backend_nodes[j][i]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                    }
                    for (size_t j = 0; j < n_backends; j++) {
                        cg.backend_cgraphs[j][n_subgraphs].offset = i_start;
                    }
                    cg.dist_argmax_nodes.push_back(node);
                    n_subgraphs++;
                    i_start = i + 1;
                    continue;
                }
                const ggml_backend_meta_split_axis node_ax = get_node_axis(i);
                if (node_ax == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                const bool new_subgraph = i + 1 == cgraph->n_nodes || node_ax == GGML_BACKEND_SPLIT_AXIS_PARTIAL;
                if (!new_subgraph) {
                    continue;
                }

                const int i_delayed = get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the dependent nodes until that point also need to have their compute flag disabled,
                //     while unrelated nodes skipped over by get_i_delayed must keep their compute flag intact.
                if (i_delayed > i) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(cgraph->nodes[i_delayed]));
                    for (size_t j = 0; j < n_backends; j++) {
                        if ((cg.backend_nodes[j][i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            std::set<const ggml_tensor *> disabled;
                            disabled.insert(cg.backend_nodes[j][i]);
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                ggml_tensor * node_ii = cg.backend_nodes[j][ii];
                                if ((node_ii->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    disabled.insert(node_ii);
                                    continue;
                                }
                                bool depends = node_ii->view_src != nullptr && disabled.count(node_ii->view_src);
                                for (int s = 0; !depends && s < GGML_MAX_SRC; s++) {
                                    if (node_ii->src[s] != nullptr && disabled.count(node_ii->src[s])) {
                                        depends = true;
                                    }
                                }
                                if (depends) {
                                    node_ii->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                                    disabled.insert(node_ii);
                                }
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    cg.backend_cgraphs[j][n_subgraphs].offset = i_start;
                }
                cg.dist_argmax_nodes.push_back(nullptr);
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        cg.uid         = cgraph->uid;
        cg.n_nodes     = cgraph->n_nodes;
        cg.n_leafs     = cgraph->n_leafs;
        cg.first_node  = const_cast<ggml_tensor *>(first_node);
        cg.last_node   = const_cast<ggml_tensor *>(last_node);
        cg.has_grads   = has_grads;
        cg.n_subgraphs = n_subgraphs;
        if (cg.has_dist_argmax) {
            cg.k3_sg_state = -1;
        }

        const int64_t w6e_t_alloc0 = w6e_prof ? ggml_time_us() : 0;
        if (max_tmp_size > backend_ctx->max_tmp_size && backend_ctx->k3_rank < 0) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        std::vector<size_t> sg_nodes(n_subgraphs);
        for (size_t i = 0; i < n_subgraphs; i++) {
            const size_t i_node_start = cg.backend_cgraphs[0][i].offset;
            const size_t i_node_stop  = i + 1 < n_subgraphs ? cg.backend_cgraphs[0][i + 1].offset : (size_t) cgraph->n_nodes;
            sg_nodes[i] = i_node_stop - i_node_start;
        }
        bool need_realloc = (cg.ctx == nullptr) || (n_subgraphs > cg.max_subgraphs) || (cg.sg_cap.size() < n_subgraphs);
        if (!need_realloc) {
            for (size_t i = 0; i < n_subgraphs; i++) {
                if (sg_nodes[i] > cg.sg_cap[i]) {
                    need_realloc = true;
                    break;
                }
            }
        }
        if (need_realloc) {
            cg.max_subgraphs = std::max(cg.max_subgraphs, n_subgraphs);
            if (cg.sg_cap.size() < cg.max_subgraphs) {
                cg.sg_cap.resize(cg.max_subgraphs, 0);
            }
            for (size_t i = 0; i < n_subgraphs; i++) {
                cg.sg_cap[i] = std::max(cg.sg_cap[i], std::max<size_t>(sg_nodes[i] + 16, 32));
            }
            for (size_t i = n_subgraphs; i < cg.max_subgraphs; i++) {
                if (cg.sg_cap[i] == 0) {
                    cg.sg_cap[i] = 32;
                }
            }
            size_t n_active_cgraphs = 0;
            for (size_t j = 0; j < n_backends; j++) {
                if (!is_k3 || !ggml_backend_is_phantom(backend_ctx->backend_configs[j].backend)) {
                    n_active_cgraphs++;
                }
            }
            size_t mem_per_device_graphs_main = 0;
            for (size_t i = 0; i < cg.max_subgraphs; i++) {
                mem_per_device_graphs_main += ggml_graph_overhead_custom(cg.sg_cap[i], /*grads =*/ false);
            }
            const size_t n_nodes_per_device = is_k3 ? 0 : 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = is_k3 ? 0 : 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*cg.max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*cg.max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_active_cgraphs * mem_per_device_graphs_main + n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux) + 4096,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            cg.ctx.reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                const bool skip_phantom = is_k3 && ggml_backend_is_phantom(backend_ctx->backend_configs[j].backend);
                for (size_t i = 0; i < cg.max_subgraphs; i++) {
                    cg.backend_cgraphs[j][i].cgraph_main = skip_phantom
                        ? nullptr
                        : ggml_new_graph_custom(cg.ctx.get(), cg.sg_cap[i], /*grads =*/ false);
                }
            }
            if (n_cgraphs_per_device > 0) {
                cg.cgraphs_aux.resize(n_backends*n_cgraphs_per_device*cg.max_subgraphs);
                for (size_t k = 0; k < cg.cgraphs_aux.size(); k++) {
                    cg.cgraphs_aux[k] = ggml_new_graph_custom(cg.ctx.get(), 1, cgraph->grads);
                }
            } else {
                cg.cgraphs_aux.clear();
            }
            if (n_nodes_per_device > 0) {
                cg.nodes_aux.resize(n_backends*n_nodes_per_device*cg.max_subgraphs);
                for (size_t k = 0; k < cg.nodes_aux.size(); k++) {
                    cg.nodes_aux[k] = ggml_new_tensor_1d(cg.ctx.get(), GGML_TYPE_F32, 1);
                }
            } else {
                cg.nodes_aux.clear();
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            if (is_k3 && ggml_backend_is_phantom(backend_ctx->backend_configs[j].backend)) {
                continue;
            }
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = cg.backend_cgraphs[j][i_graph].cgraph_main;
                const size_t i_node_start = cg.backend_cgraphs[j][i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? cg.backend_cgraphs[j][i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = cg.backend_nodes[j][i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }

        // Precompute safe async large-AR overlap flags for K3 SPMD subgraphs.
        const int64_t w6e_t_ov0 = w6e_prof ? ggml_time_us() : 0;
        cg.sg_overlap_ar.assign(n_subgraphs, 0);
        if (backend_ctx->k3_rank >= 0 && n_subgraphs > 1 && backend_ctx->k3_small_max_bytes_fn != nullptr) {
            const size_t j0 = (size_t) (2 * backend_ctx->k3_rank);
            const size_t j1 = (size_t) (2 * backend_ctx->k3_rank + 1);
            const size_t small_max = backend_ctx->k3_small_max_bytes_fn(backend_ctx->comm_ctx);
            auto root_of = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t && t->view_src) {
                    t = t->view_src;
                }
                return t;
            };
            auto ranges_overlap = [](const void * a_ptr, size_t a_len, const void * b_ptr, size_t b_len) -> bool {
                if (!a_ptr || !b_ptr || a_len == 0 || b_len == 0) {
                    return false;
                }
                const uintptr_t a0 = (uintptr_t) a_ptr;
                const uintptr_t b0 = (uintptr_t) b_ptr;
                return a0 < b0 + b_len && b0 < a0 + a_len;
            };
            std::unordered_set<const ggml_tensor *> seen;
            seen.reserve(256);
            auto touches_tensor = [&](const ggml_cgraph * next_cg, const ggml_tensor * ar_t) -> bool {
                seen.clear();
                const ggml_tensor * ar_root = root_of(ar_t);
                const void * ar_data = ar_t->data;
                const size_t ar_sz = ggml_nbytes(ar_t);
                const bool check_range = (ar_data != nullptr && ar_sz > 0);
                auto check_one = [&](const ggml_tensor * x) -> bool {
                    if (!x || !seen.insert(x).second) {
                        return false;
                    }
                    if (root_of(x) == ar_root) {
                        return true;
                    }
                    return check_range && ranges_overlap(x->data, ggml_nbytes(x), ar_data, ar_sz);
                };
                for (int k = 0; k < next_cg->n_nodes; ++k) {
                    const ggml_tensor * nd = next_cg->nodes[k];
                    if (check_one(nd) || check_one(nd->view_src)) {
                        return true;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (nd->src[s] && check_one(nd->src[s])) {
                            return true;
                        }
                    }
                }
                return false;
            };
            for (size_t i = 0; i + 1 < n_subgraphs; ++i) {
                ggml_cgraph * cg0_i = cg.backend_cgraphs[j0][i].cgraph_main;
                ggml_cgraph * cg1_i = cg.backend_cgraphs[j1][i].cgraph_main;
                ggml_tensor * t0 = cg0_i->nodes[cg0_i->n_nodes - 1];
                ggml_tensor * t1 = cg1_i->nodes[cg1_i->n_nodes - 1];
                if (!t0 || !t1 || t0->type != t1->type ||
                        (t0->type != GGML_TYPE_F32 && t0->type != GGML_TYPE_F16)) {
                    continue;
                }
                const int64_t ne = ggml_nelements(t0);
                if (ne <= 0 || ggml_nelements(t1) != ne ||
                        !ggml_is_contiguously_allocated(t0) || !ggml_is_contiguously_allocated(t1) ||
                        (t0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                        (t1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                const size_t min_wire = (size_t) ne * 2u;
                if (min_wire <= small_max) {
                    continue;
                }
                ggml_cgraph * cg0_next = cg.backend_cgraphs[j0][i + 1].cgraph_main;
                ggml_cgraph * cg1_next = cg.backend_cgraphs[j1][i + 1].cgraph_main;
                if (!touches_tensor(cg0_next, t0) && !touches_tensor(cg1_next, t1)) {
                    cg.sg_overlap_ar[i] = 1;
                }
            }
        }
        if (w6e_prof) {
            const int64_t w6e_rb_end = ggml_time_us();
            w6e_rebuild_us = w6e_rb_end - w6e_rb0;
            if (cg.n_subgraphs > 16 && backend_ctx->k3_rank <= 0) {
                fprintf(stderr, "[W6E_META_RB] uid=%" PRIu64 " nodes=%d sg=%zu init=%.2f split=%.2f alloc=%.2f ov=%.2f ms\n",
                        cgraph->uid, cgraph->n_nodes, cg.n_subgraphs,
                        (w6e_t_split0 - w6e_t_init0) / 1000.0,
                        (w6e_t_alloc0 - w6e_t_split0) / 1000.0,
                        (w6e_t_ov0 - w6e_t_alloc0) / 1000.0,
                        (w6e_rb_end - w6e_t_ov0) / 1000.0);
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = cg.nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = cg.cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = cg.backend_cgraphs[j][i].cgraph_main->nodes[cg.backend_cgraphs[j][i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = cg.backend_cgraphs[j_src][i].cgraph_main->nodes[cg.backend_cgraphs[j_src][i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = cg.backend_cgraphs[j_dst][i].cgraph_main->nodes[cg.backend_cgraphs[j_dst][i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = cg.backend_cgraphs[j - 2*offset_j_max][i].cgraph_main->nodes[cg.backend_cgraphs[j - 2*offset_j_max][i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = cg.backend_cgraphs[j][i].cgraph_main->nodes[cg.backend_cgraphs[j][i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    static const bool ar_stats = getenv("GGML_META_AR_STATS") != nullptr && atoi(getenv("GGML_META_AR_STATS")) != 0;
    size_t n_native_ar   = 0;
    size_t n_overlap_ar  = 0;
    size_t n_fallback_ar = 0;

    auto cork_all = [&]() {
        for (size_t j = 0; j < n_backends; j++) {
            if (backend_ctx->cork_fns[j]) {
                backend_ctx->cork_fns[j](backend_ctx->backend_configs[j].backend);
            }
        }
    };
    auto uncork_all = [&]() {
        for (size_t j = 0; j < n_backends; j++) {
            if (backend_ctx->uncork_fns[j]) {
                backend_ctx->uncork_fns[j](backend_ctx->backend_configs[j].backend);
            }
        }
    };
    struct cork_guard_t {
        decltype(uncork_all) & fn;
        bool active = true;
        ~cork_guard_t() {
            if (active) {
                fn();
            }
        }
    };

    static const bool k3_sg_enabled = getenv("GGML_META_K3_SINGLE_GRAPH") == nullptr || atoi(getenv("GGML_META_K3_SINGLE_GRAPH")) != 0;
    static const int k3_sg_min_calls = []() {
        const char * env = getenv("GGML_META_K3_SG_MIN_CALLS");
        const int val = env != nullptr ? atoi(env) : 4;
        return std::max(1, std::min(32, val));
    }();
    static const int k3_sg_min_calls_decode = []() {
        const char * env = getenv("GGML_META_K3_SG_MIN_CALLS_DECODE");
        const int val = env != nullptr ? atoi(env) : 1;
        return std::max(1, std::min(32, val));
    }();
    if (k3_sg_enabled &&
            backend_ctx->k3_rank >= 0 &&
            backend_ctx->k3_sg_replay_fn != nullptr &&
            backend_ctx->k3_sg_check_fn != nullptr &&
            backend_ctx->k3_sg_eval_eager_fn != nullptr &&
            backend_ctx->k3_sg_capture_launch_fn != nullptr &&
            cgraph->uid != 0 &&
            backend_ctx->graph_cache_enabled &&
            cg.k3_sg_state >= 0 &&
            cg.n_subgraphs > 1) {
        if (cg.k3_exec[0] != nullptr && cg.k3_exec[1] != nullptr) {
            const int rc = backend_ctx->k3_sg_replay_fn(
                backend_ctx->comm_ctx, cg.k3_exec[0], cg.k3_exec[1],
                cg.k3_ar_count, cg.k3_graph_epoch[0], cg.k3_graph_epoch[1]);
            if (rc == 1) {
                backend_ctx->ar_stats_calls++;
                return GGML_STATUS_SUCCESS;
            }
            if (rc < 0) {
                return GGML_STATUS_FAILED;
            }
            backend_ctx->destroy_k3_sg(cg);
        }

        const size_t j0 = (size_t) (2 * backend_ctx->k3_rank);
        const size_t j1 = (size_t) (2 * backend_ctx->k3_rank + 1);
        const size_t n_sg = cg.n_subgraphs;
        std::vector<ggml_cgraph *> cgraphs0(n_sg), cgraphs1(n_sg);
        std::vector<ggml_tensor *> ar_t0(n_sg - 1), ar_t1(n_sg - 1);
        for (size_t i = 0; i < n_sg; ++i) {
            cgraphs0[i] = cg.backend_cgraphs[j0][i].cgraph_main;
            cgraphs1[i] = cg.backend_cgraphs[j1][i].cgraph_main;
            if (i + 1 < n_sg) {
                ar_t0[i] = cgraphs0[i]->nodes[cgraphs0[i]->n_nodes - 1];
                ar_t1[i] = cgraphs1[i]->nodes[cgraphs1[i]->n_nodes - 1];
            }
        }
        if (cg.k3_sg_state == 0) {
            cg.k3_sg_state = backend_ctx->k3_sg_check_fn(
                backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data()) ? 1 : -1;
        }
        if (cg.k3_sg_state == 1) {
            const bool is_decode_sg = !ar_t0.empty() && ar_t0[0] != nullptr && ggml_nelements(ar_t0[0]) <= 32768;
            const int min_calls = is_decode_sg ? k3_sg_min_calls_decode : k3_sg_min_calls;
            if (cg.k3_sg_calls < (uint32_t) min_calls) {
                if (!backend_ctx->k3_sg_eval_eager_fn(
                        backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data())) {
                    return GGML_STATUS_FAILED;
                }
                cg.k3_sg_calls++;
                backend_ctx->ar_stats_calls++;
                return GGML_STATUS_SUCCESS;
            }
            if (!backend_ctx->k3_sg_capture_launch_fn(
                    backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data(),
                    &cg.k3_exec[0], &cg.k3_exec[1], &cg.k3_ar_count, &cg.k3_graph_epoch[0], &cg.k3_graph_epoch[1])) {
                return GGML_STATUS_FAILED;
            }
            cg.k3_sg_calls++;
            if (ar_stats) {
                fprintf(stderr, "[META_K3_SG] captured uid=%" PRIu64 " nodes=%d sg=%zu ars=%u\n",
                        cgraph->uid, cgraph->n_nodes, n_sg, cg.k3_ar_count);
            }
            backend_ctx->ar_stats_calls++;
            return GGML_STATUS_SUCCESS;
        }
    }

    static const bool tp2_sg_enabled = getenv("GGML_META_LOCAL_TP2_SINGLE_GRAPH") == nullptr || atoi(getenv("GGML_META_LOCAL_TP2_SINGLE_GRAPH")) != 0;
    if (tp2_sg_enabled &&
            backend_ctx->k3_rank < 0 &&
            n_backends == 2 &&
            backend_ctx->tp2_sg_replay_fn != nullptr &&
            backend_ctx->tp2_sg_check_fn != nullptr &&
            backend_ctx->tp2_sg_eval_eager_fn != nullptr &&
            backend_ctx->tp2_sg_capture_launch_fn != nullptr &&
            cgraph->uid != 0 &&
            backend_ctx->graph_cache_enabled &&
            cg.k3_sg_state >= 0 &&
            cg.n_subgraphs > 1) {
        if (cg.k3_exec[0] != nullptr && cg.k3_exec[1] != nullptr) {
            const int rc = backend_ctx->tp2_sg_replay_fn(
                backend_ctx->comm_ctx, cg.k3_exec[0], cg.k3_exec[1],
                cg.k3_ar_count, cg.k3_graph_epoch[0], cg.k3_graph_epoch[1]);
            if (rc == 1) {
                backend_ctx->ar_stats_calls++;
                return GGML_STATUS_SUCCESS;
            }
            if (rc < 0) {
                backend_ctx->destroy_k3_sg(cg);
                cg.k3_sg_state = -1;
            } else {
                backend_ctx->destroy_k3_sg(cg);
            }
        }

        if (cg.k3_sg_state >= 0) {
            const size_t n_sg = cg.n_subgraphs;
            std::vector<ggml_cgraph *> cgraphs0(n_sg), cgraphs1(n_sg);
            std::vector<ggml_tensor *> ar_t0(n_sg - 1), ar_t1(n_sg - 1);
            for (size_t i = 0; i < n_sg; ++i) {
                cgraphs0[i] = cg.backend_cgraphs[0][i].cgraph_main;
                cgraphs1[i] = cg.backend_cgraphs[1][i].cgraph_main;
                if (i + 1 < n_sg) {
                    ar_t0[i] = cgraphs0[i]->nodes[cgraphs0[i]->n_nodes - 1];
                    ar_t1[i] = cgraphs1[i]->nodes[cgraphs1[i]->n_nodes - 1];
                }
            }
            if (cg.k3_sg_state == 0) {
                cg.k3_sg_state = backend_ctx->tp2_sg_check_fn(
                    backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data()) ? 1 : -1;
            }
            if (cg.k3_sg_state == 1) {
                if (cg.k3_sg_calls == 0) {
                    if (!backend_ctx->tp2_sg_eval_eager_fn(
                            backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data())) {
                        return GGML_STATUS_FAILED;
                    }
                    cg.k3_sg_calls = 1;
                    backend_ctx->ar_stats_calls++;
                    return GGML_STATUS_SUCCESS;
                }
                if (backend_ctx->tp2_sg_capture_launch_fn(
                        backend_ctx->comm_ctx, cgraphs0.data(), cgraphs1.data(), n_sg, ar_t0.data(), ar_t1.data(),
                        &cg.k3_exec[0], &cg.k3_exec[1], &cg.k3_ar_count, &cg.k3_graph_epoch[0], &cg.k3_graph_epoch[1])) {
                    cg.k3_sg_calls++;
                    if (ar_stats) {
                        fprintf(stderr, "[META_TP2_SG] captured uid=%" PRIu64 " nodes=%d sg=%zu ars=%u\n",
                                cgraph->uid, cgraph->n_nodes, n_sg, cg.k3_ar_count);
                    }
                    backend_ctx->ar_stats_calls++;
                    return GGML_STATUS_SUCCESS;
                }
                cg.k3_sg_state = -1;
            }
        }
    }

    auto eval_dist_argmax = [&](size_t sg_idx) -> bool {
        if (sg_idx >= cg.dist_argmax_nodes.size() || cg.dist_argmax_nodes[sg_idx] == nullptr) {
            return true;
        }
        ggml_tensor * am = cg.dist_argmax_nodes[sg_idx];
        const ggml_tensor * src = am->src[0];
        const int n_rows = (int) src->ne[1];
        std::vector<int32_t> ids((size_t) n_rows, 0);
        std::vector<float>   vals((size_t) n_rows, 0.0f);
        if (!ggml_backend_meta_get_logits_topk(backend, src, n_rows, 1, ids.data(), vals.data(), 0.0f)) {
            GGML_LOG_ERROR("[META_DIST_ARGMAX] get_logits_topk failed for %s (n_rows=%d)\n", am->name, n_rows);
            return false;
        }
        if (backend_ctx->k3_rank >= 0 && backend_ctx->k3_broadcast_bytes_fn != nullptr) {
            if (!backend_ctx->k3_broadcast_bytes_fn(backend_ctx->comm_ctx, ids.data(), (size_t) n_rows * sizeof(int32_t), 0)) {
                GGML_LOG_ERROR("[META_DIST_ARGMAX] k3_broadcast_bytes failed for %s\n", am->name);
                return false;
            }
        }
        for (size_t j = 0; j < n_backends; j++) {
            if (ggml_backend_is_phantom(backend_ctx->backend_configs[j].backend)) {
                continue;
            }
            ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(am, j);
            if (st != nullptr) {
                ggml_backend_tensor_set(st, ids.data(), 0, (size_t) n_rows * sizeof(int32_t));
            }
        }
        return true;
    };

    static const bool k3_prefill_eager = getenv("GGML_META_K3_PREFILL_EAGER") == nullptr || atoi(getenv("GGML_META_K3_PREFILL_EAGER")) != 0;
    static const bool k3_large_overlap = getenv("GGML_META_K3_LARGE_OVERLAP") == nullptr || atoi(getenv("GGML_META_K3_LARGE_OVERLAP")) != 0;
    if (k3_prefill_eager &&
            backend_ctx->k3_rank >= 0 &&
            cg.k3_sg_state == -1 &&
            cg.n_subgraphs > 1 &&
            backend_ctx->k3_eval_eager_pair_fn != nullptr) {
        const size_t j0 = (size_t) (2 * backend_ctx->k3_rank);
        const size_t j1 = (size_t) (2 * backend_ctx->k3_rank + 1);
        alignas(16) uint8_t pend_req[128] = {};
        bool has_pend = false;
        auto finish_pend = [&]() -> bool {
            if (!has_pend) {
                return true;
            }
            has_pend = false;
            const int64_t tw0 = w6e_prof ? ggml_time_us() : 0;
            const bool ok = backend_ctx->k3_large_wait_fn(backend_ctx->comm_ctx, pend_req);
            if (w6e_prof) {
                w6e_wait_us += ggml_time_us() - tw0;
            }
            return ok;
        };
        auto finish_pend_cb = [](void * ud) -> bool {
            return (*static_cast<decltype(finish_pend) *>(ud))();
        };
        std::vector<ggml_tensor *> nodes(n_backends, nullptr);
        for (size_t i = 0; i < cg.n_subgraphs; i++) {
            ggml_cgraph * cg0_i = cg.backend_cgraphs[j0][i].cgraph_main;
            ggml_cgraph * cg1_i = cg.backend_cgraphs[j1][i].cgraph_main;
            const int64_t te0 = w6e_prof ? ggml_time_us() : 0;
            const bool eval_ok = backend_ctx->k3_eval_eager_pair_ex_fn != nullptr
                ? backend_ctx->k3_eval_eager_pair_ex_fn(backend_ctx->comm_ctx, cg0_i, cg1_i, finish_pend_cb, &finish_pend)
                : backend_ctx->k3_eval_eager_pair_fn(backend_ctx->comm_ctx, cg0_i, cg1_i);
            if (w6e_prof) {
                w6e_eval_us += ggml_time_us() - te0;
            }
            if (!eval_ok) {
                (void) finish_pend();
                return GGML_STATUS_FAILED;
            }
            if (!finish_pend()) {
                return GGML_STATUS_FAILED;
            }
            if (i < cg.dist_argmax_nodes.size() && cg.dist_argmax_nodes[i] != nullptr) {
                if (!eval_dist_argmax(i)) {
                    return GGML_STATUS_FAILED;
                }
            } else if (i + 1 < cg.n_subgraphs) {
                ggml_tensor * t0 = cg0_i->nodes[cg0_i->n_nodes - 1];
                ggml_tensor * t1 = cg1_i->nodes[cg1_i->n_nodes - 1];
                bool submitted = false;
                if (k3_large_overlap &&
                        i < cg.sg_overlap_ar.size() && cg.sg_overlap_ar[i] != 0 &&
                        backend_ctx->k3_large_submit_fn != nullptr &&
                        backend_ctx->k3_large_wait_fn != nullptr) {
                    const int64_t ts0 = w6e_prof ? ggml_time_us() : 0;
                    submitted = backend_ctx->k3_large_submit_fn(backend_ctx->comm_ctx, t0, t1, pend_req, sizeof(pend_req));
                    if (w6e_prof) {
                        w6e_submit_us += ggml_time_us() - ts0;
                    }
                }
                if (submitted) {
                    has_pend = true;
                    n_overlap_ar++;
                    n_native_ar++;
                } else {
                    for (size_t j = 0; j < n_backends; j++) {
                        const size_t i_node_stop = (i + 1 < cg.n_subgraphs) ? cg.backend_cgraphs[j][i + 1].offset : (size_t) cg.n_nodes;
                        nodes[j] = cg.backend_nodes[j][i_node_stop - 1];
                    }
                    const int64_t tw0 = w6e_prof ? ggml_time_us() : 0;
                    const bool ar_ok = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
                    if (w6e_prof) {
                        w6e_wait_us += ggml_time_us() - tw0;
                    }
                    if (ar_ok) {
                        n_native_ar++;
                    } else {
                        GGML_LOG_ERROR("[META_K3] prefill allreduce failed on sg=%zu name=%s op=%s type=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]\n",
                                       i, t0->name, ggml_op_name(t0->op), ggml_type_name(t0->type),
                                       t0->ne[0], t0->ne[1], t0->ne[2], t0->ne[3]);
                        return GGML_STATUS_FAILED;
                    }
                }
            }
        }
        if (!finish_pend()) {
            return GGML_STATUS_FAILED;
        }
        if (w6e_prof && cg.n_subgraphs > 16 && backend_ctx->k3_rank <= 0) {
            const int64_t w6e_t_end = ggml_time_us();
            fprintf(stderr, "[W6E_META] uid=%" PRIu64 " nodes=%d sg=%zu rb=%d ov=%zu rebuild=%.2f eval=%.2f wait=%.2f submit=%.2f tot=%.2f ms\n",
                    cgraph->uid, cgraph->n_nodes, cg.n_subgraphs, (int) needs_rebuild, n_overlap_ar,
                    w6e_rebuild_us / 1000.0, w6e_eval_us / 1000.0, w6e_wait_us / 1000.0, w6e_submit_us / 1000.0,
                    (w6e_t_end - w6e_t0) / 1000.0);
        }
        if (ar_stats && (needs_rebuild || backend_ctx->ar_stats_calls < 20)) {
            fprintf(stderr, "[META_AR_STATS] uid=%" PRIu64 " nodes=%d subgraphs=%zu rebuild=%d native_ar=%zu overlap_ar=%zu fallback_ar=%zu\n",
                    cgraph->uid, cgraph->n_nodes, cg.n_subgraphs, (int) needs_rebuild, n_native_ar, n_overlap_ar, n_fallback_ar);
        }
        backend_ctx->ar_stats_calls++;
        return GGML_STATUS_SUCCESS;
    }

    cork_all();
    cork_guard_t cork_guard{uncork_all, true};

    std::vector<ggml_tensor *> ar_nodes;
    ar_nodes.reserve(n_backends);
    for (size_t i = 0; i < cg.n_subgraphs; i++) {
        const int64_t te0 = w6e_prof ? ggml_time_us() : 0;
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            if (ggml_backend_is_phantom(bcj.backend)) {
                continue;
            }
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cg.backend_cgraphs[j][i].cgraph_main);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
        }
        if (w6e_prof) {
            w6e_eval_us += ggml_time_us() - te0;
        }

        if (i < cg.dist_argmax_nodes.size() && cg.dist_argmax_nodes[i] != nullptr) {
            if (cork_guard.active) {
                uncork_all();
                cork_guard.active = false;
            }
            if (!eval_dist_argmax(i)) {
                return GGML_STATUS_FAILED;
            }
            cork_all();
            cork_guard.active = true;
        } else if (n_backends > 1 && i < cg.n_subgraphs - 1) {
            bool backend_allreduce_success = false;
            const int64_t tw0 = w6e_prof ? ggml_time_us() : 0;
            if (backend_ctx->comm_ctx) {
                ar_nodes.clear();
                for (size_t j = 0; j < n_backends; j++) {
                    const size_t i_node_stop = (i + 1 < cg.n_subgraphs) ? cg.backend_cgraphs[j][i + 1].offset : (size_t) cg.n_nodes;
                    ar_nodes.push_back(cg.backend_nodes[j][i_node_stop - 1]);
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, ar_nodes.data());
            }
            if (w6e_prof) {
                w6e_wait_us += ggml_time_us() - tw0;
            }

            if (backend_allreduce_success) {
                n_native_ar++;
            } else {
                if (backend_ctx->k3_rank >= 0) {
                    ggml_cgraph * cgo = cg.backend_cgraphs[backend_ctx->comm_owner_idx][i].cgraph_main;
                    ggml_tensor * t0  = cgo->nodes[cgo->n_nodes - 1];
                    GGML_LOG_ERROR("[META_K3] allreduce failed on sg=%zu name=%s op=%s type=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]\n",
                                   i, t0->name, ggml_op_name(t0->op), ggml_type_name(t0->type),
                                   t0->ne[0], t0->ne[1], t0->ne[2], t0->ne[3]);
                    return GGML_STATUS_FAILED;
                }
                n_fallback_ar++;
                if (ar_stats) {
                    ggml_cgraph * cg0 = cg.backend_cgraphs[0][i].cgraph_main;
                    ggml_tensor * t0  = cg0->nodes[cg0->n_nodes - 1];
                    std::string flags_s;
                    for (size_t j = 0; j < n_backends; j++) {
                        ggml_cgraph * cgj = cg.backend_cgraphs[j][i].cgraph_main;
                        ggml_tensor * tj  = cgj->nodes[cgj->n_nodes - 1];
                        if (j > 0) flags_s += ",";
                        flags_s += std::to_string((int) tj->flags);
                    }
                    fprintf(stderr, "[META_AR_FALLBACK] sg=%zu name=%s op=%s type=%s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] flags={%s}\n",
                            i, t0->name, ggml_op_name(t0->op), ggml_type_name(t0->type),
                            t0->ne[0], t0->ne[1], t0->ne[2], t0->ne[3], flags_s.c_str());
                }
                uncork_all();
                cork_guard.active = false;
                const int64_t tfb0 = w6e_prof ? ggml_time_us() : 0;
                const ggml_status status = allreduce_fallback(i);
                if (w6e_prof) {
                    w6e_wait_us += ggml_time_us() - tfb0;
                }
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
                cork_all();
                cork_guard.active = true;
            }
        }
    }
    if (cork_guard.active) {
        uncork_all();
        cork_guard.active = false;
    }
    if (w6e_prof && cg.n_subgraphs > 16 && backend_ctx->k3_rank <= 0) {
        const int64_t w6e_t_end = ggml_time_us();
        fprintf(stderr, "[W6E_META] uid=%" PRIu64 " nodes=%d sg=%zu rb=%d ov=%zu rebuild=%.2f eval=%.2f wait=%.2f submit=%.2f tot=%.2f ms\n",
                cgraph->uid, cgraph->n_nodes, cg.n_subgraphs, (int) needs_rebuild, n_overlap_ar,
                w6e_rebuild_us / 1000.0, w6e_eval_us / 1000.0, w6e_wait_us / 1000.0, w6e_submit_us / 1000.0,
                (w6e_t_end - w6e_t0) / 1000.0);
    }
    if (ar_stats && (needs_rebuild || backend_ctx->ar_stats_calls < 20)) {
        fprintf(stderr, "[META_AR_STATS] uid=%" PRIu64 " nodes=%d subgraphs=%zu rebuild=%d native_ar=%zu overlap_ar=%zu fallback_ar=%zu\n",
                cgraph->uid, cgraph->n_nodes, cg.n_subgraphs, (int) needs_rebuild, n_native_ar, n_overlap_ar, n_fallback_ar);
    }
    backend_ctx->ar_stats_calls++;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    GGML_ASSERT(event != nullptr);
    GGML_ASSERT(ggml_backend_meta_simple_devs_match(backend->device, event->device));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    const ggml_backend_meta_event *   event_ctx   = (const ggml_backend_meta_event *) event->context;
    GGML_ASSERT(backend_ctx->backend_configs.size() == event_ctx->simple_events.size());
    for (size_t i = 0; i < event_ctx->simple_events.size(); i++) {
        ggml_backend_event_record(event_ctx->simple_events[i], backend_ctx->backend_configs[i].backend);
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    GGML_ASSERT(event != nullptr);
    GGML_ASSERT(ggml_backend_meta_simple_devs_match(backend->device, event->device));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    const ggml_backend_meta_event *   event_ctx   = (const ggml_backend_meta_event *) event->context;
    GGML_ASSERT(backend_ctx->backend_configs.size() == event_ctx->simple_events.size());
    for (size_t i = 0; i < event_ctx->simple_events.size(); i++) {
        ggml_backend_event_wait(backend_ctx->backend_configs[i].backend, event_ctx->simple_events[i]);
    }
}

static void ggml_backend_meta_graph_optimize(
        ggml_backend_t backend,
        struct ggml_cgraph * cgraph,
        struct ggml_backend_graph_optimize_params * params) {
    static const bool enabled = getenv("GGML_META_GRAPH_OPTIMIZE") == nullptr || atoi(getenv("GGML_META_GRAPH_OPTIMIZE")) != 0;
    if (!enabled || !ggml_backend_is_meta(backend) || cgraph == nullptr || params == nullptr) {
        return;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    if (backend_ctx->meta_graph_optimize_fn != nullptr) {
        backend_ctx->meta_graph_optimize_fn(cgraph, params);
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ ggml_backend_meta_event_record,
    /* .event_wait              = */ ggml_backend_meta_event_wait,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

enum ggml_backend_meta_split_axis ggml_backend_meta_tensor_split_axis(const struct ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    }
    return ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true).axis;
}

size_t ggml_backend_meta_tensor_shards(const struct ggml_tensor * tensor, int64_t * ne, size_t n_max) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return 0;
    }
    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    if (ss.axis < 0 || ss.axis >= GGML_MAX_DIMS) {
        return 0;
    }
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    for (size_t j = 0; j < n_bufs && j < n_max; j++) {
        ne[j] = 0;
        for (size_t s = 0; s < ss.n_segments; s++) {
            ne[j] += ss.ne[s*n_bufs + j] * ss.nr[s];
        }
    }
    return n_bufs;
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

typedef bool (*ggml_backend_cuda_memset_tensor_async_t)(
    ggml_backend_t backend,
    struct ggml_tensor * tensor,
    uint8_t value,
    size_t offset,
    size_t size);

bool ggml_backend_meta_memset_tensor_async(
        ggml_backend_t backend,
        struct ggml_tensor * tensor,
        uint8_t value,
        size_t offset,
        size_t size) {
    if (!ggml_backend_is_meta(backend) || tensor == nullptr || tensor->buffer == nullptr ||
            !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tensor->buffer);
    ggml_backend_dev_t buf_dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    if (buf_dev == nullptr || !ggml_backend_meta_simple_devs_match(backend->device, buf_dev)) {
        return false;
    }

    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (n_backends != ggml_backend_meta_buffer_n_bufs(tensor->buffer)) {
        return false;
    }

    const ggml_backend_meta_split_state split_state =
        ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (!ggml_is_contiguous(tensor) && split_state.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    if (size == 0) {
        return true;
    }

    if (n_backends > GGML_BACKEND_META_MAX_DEVICES) {
        return false;
    }
    ggml_backend_t simple_backends[GGML_BACKEND_META_MAX_DEVICES] = {};
    ggml_tensor *  simple_tensors[GGML_BACKEND_META_MAX_DEVICES]  = {};
    ggml_backend_cuda_memset_tensor_async_t fns[GGML_BACKEND_META_MAX_DEVICES] = {};
    for (size_t j = 0; j < n_backends; j++) {
        ggml_backend_t sb = ggml_backend_meta_simple_backend(backend, j);
        simple_backends[j] = sb;
        if (ggml_backend_is_phantom(sb)) {
            continue;
        }
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (st == nullptr) {
            return false;
        }
        simple_tensors[j] = st;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(sb));
        fns[j] = reg ? (ggml_backend_cuda_memset_tensor_async_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_memset_tensor_async") : nullptr;
        if (fns[j] == nullptr) {
            return false;
        }
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        if (split_state.axis < 0 || split_state.axis >= GGML_MAX_DIMS ||
                split_state.nr[0] == 0 || tensor->ne[3] != 1) {
            return false;
        }
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            if (tensor->ne[2] != 1 || tensor->nb[1] == 0) {
                return false;
            }
            const size_t row_stride = tensor->nb[1];
            if (offset % row_stride != 0 || size % row_stride != 0) {
                return false;
            }
            const int64_t row_start = (int64_t) (offset / row_stride);
            const int64_t row_count = (int64_t) (size   / row_stride);
            if (row_start + row_count > tensor->ne[1]) {
                return false;
            }
            if (row_count == 0) {
                return true;
            }
            const int64_t blck_size = ggml_blck_size(tensor->type);
            if (blck_size <= 0) {
                return false;
            }
            size_t total_bytes[GGML_BACKEND_META_MAX_DEVICES] = {};
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t j = 0; j < n_backends; j++) {
                    if (split_state.ne[s*n_backends + j] % blck_size != 0) {
                        return false;
                    }
                    total_bytes[j] += (size_t) (split_state.ne[s*n_backends + j] / blck_size) * tensor->nb[0] * split_state.nr[s];
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (ggml_backend_is_phantom(simple_backends[j]) || total_bytes[j] == 0) {
                    continue;
                }
                ggml_tensor * st = simple_tensors[j];
                if (total_bytes[j] == st->nb[1]) {
                    if (!fns[j](simple_backends[j], st, value, (size_t) row_start * st->nb[1], (size_t) row_count * st->nb[1])) {
                        return false;
                    }
                } else {
                    for (int64_t row = 0; row < row_count; row++) {
                        if (!fns[j](simple_backends[j], st, value, (size_t) (row_start + row) * st->nb[1], total_bytes[j])) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) {
            if (tensor->nb[2] == 0) {
                return false;
            }
            const size_t row_stride = tensor->nb[2];
            if (offset % row_stride != 0 || size % row_stride != 0) {
                return false;
            }
            const int64_t row_start = (int64_t) (offset / row_stride);
            const int64_t row_count = (int64_t) (size   / row_stride);
            if (row_start + row_count > tensor->ne[2]) {
                return false;
            }
            if (row_count == 0) {
                return true;
            }
            size_t total_bytes[GGML_BACKEND_META_MAX_DEVICES] = {};
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t j = 0; j < n_backends; j++) {
                    total_bytes[j] += (size_t) split_state.ne[s*n_backends + j] * tensor->nb[1] * split_state.nr[s];
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (ggml_backend_is_phantom(simple_backends[j]) || total_bytes[j] == 0) {
                    continue;
                }
                ggml_tensor * st = simple_tensors[j];
                if (total_bytes[j] == st->nb[2]) {
                    if (!fns[j](simple_backends[j], st, value, (size_t) row_start * st->nb[2], (size_t) row_count * st->nb[2])) {
                        return false;
                    }
                } else {
                    for (int64_t row = 0; row < row_count; row++) {
                        if (!fns[j](simple_backends[j], st, value, (size_t) (row_start + row) * st->nb[2], total_bytes[j])) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        return false;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            if (chunk_size_full == 0 || offset % chunk_size_full != 0 || size % chunk_size_full != 0) {
                return false;
            }
            const int64_t i_start = (int64_t) ( offset         / chunk_size_full);
            const int64_t i_stop  = (int64_t) ((offset + size) / chunk_size_full);
            if (i_stop <= i_start) {
                return true;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (ggml_backend_is_phantom(simple_backends[j])) {
                    continue;
                }
                ggml_tensor * st = simple_tensors[j];
                const size_t chunk_size = st->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                if (!fns[j](simple_backends[j], st, value, (size_t) i_start * chunk_size, (size_t) (i_stop - i_start) * chunk_size)) {
                    return false;
                }
            }
            return true;
        }
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            if (value != 0) {
                return false;
            }
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                if (ggml_backend_is_phantom(simple_backends[j])) {
                    continue;
                }
                if (!fns[j](simple_backends[j], simple_tensors[j], value, offset, size)) {
                    return false;
                }
            }
            return true;
        }
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0 && !ggml_backend_is_phantom(simple_backends[j])) {
                    if (!fns[j](simple_backends[j], simple_tensors[j], value, offset, size)) {
                        return false;
                    }
                }
            }
            return true;
        }
        default: {
            return false;
        }
    }
}

typedef bool (*ggml_backend_cuda_topk_f32_launch_t)(
    ggml_backend_t backend,
    const struct ggml_tensor * t,
    int n_outputs,
    int k,
    int vocab_offset,
    int32_t * out_ids,
    float * out_vals,
    int32_t * out_nan);

typedef bool (*ggml_backend_cuda_topk_f32_launch_pinned_t)(
    ggml_backend_t backend,
    const struct ggml_tensor * t,
    int n_outputs,
    int k,
    int vocab_offset);

typedef bool (*ggml_backend_cuda_topk_f32_read_t)(
    ggml_backend_t backend,
    int n_outputs,
    int k,
    int32_t * out_ids,
    float * out_vals,
    int32_t * out_nan);

bool ggml_backend_meta_get_logits_topk(
        ggml_backend_t backend,
        const struct ggml_tensor * tensor,
        int n_outputs,
        int k,
        int32_t * out_ids,
        float * out_vals,
        float min_p_floor) {
    if (!ggml_backend_is_meta(backend) || tensor == nullptr || tensor->buffer == nullptr ||
        !ggml_backend_buffer_is_meta(tensor->buffer) || out_ids == nullptr || out_vals == nullptr) {
        return false;
    }
    if (tensor->type != GGML_TYPE_F32 || n_outputs <= 0 || k <= 0 || k > 64 ||
        tensor->ne[0] <= 0 || tensor->ne[1] < n_outputs || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return false;
    }

    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    const ggml_backend_meta_split_state split_state =
        ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        return false;
    }

    struct shard_job {
        ggml_backend_t backend;
        const ggml_tensor * st;
        int vocab_offset;
        int k_shard;
    };
    std::vector<shard_job> jobs;
    jobs.reserve(n_backends);

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
        int64_t off = 0;
        for (size_t j = 0; j < n_backends; ++j) {
            const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            if (st == nullptr || st->ne[0] <= 0) {
                continue;
            }
            if (st->type != GGML_TYPE_F32 || st->ne[0] < k || off > INT32_MAX) {
                return false;
            }
            ggml_backend_t sb = ggml_backend_meta_simple_backend(backend, j);
            if (!ggml_backend_is_phantom(sb)) {
                jobs.push_back({ sb, st, (int) off, k });
            }
            off += st->ne[0];
        }
        if (off != tensor->ne[0]) {
            return false;
        }
    } else if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
        const size_t src_j = backend_ctx->comm_owner_idx;
        const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, src_j);
        if (st == nullptr || st->type != GGML_TYPE_F32 || st->ne[0] < k) {
            return false;
        }
        jobs.push_back({ ggml_backend_meta_simple_backend(backend, src_j), st, 0, k });
    } else if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_backends; ++j) {
            if (split_state.ne[j] != 0) {
                const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                if (st == nullptr || st->type != GGML_TYPE_F32 || st->ne[0] < k) {
                    return false;
                }
                jobs.push_back({ ggml_backend_meta_simple_backend(backend, j), st, 0, k });
                break;
            }
        }
    } else {
        return false;
    }

    if (jobs.empty()) {
        return false;
    }

    const size_t n_jobs  = jobs.size();
    const size_t n_items = (size_t) n_outputs * k;
    std::vector<int32_t> shard_ids(n_jobs * n_items);
    std::vector<float>   shard_vals(n_jobs * n_items);
    std::vector<int32_t> shard_nan(n_jobs * (size_t) n_outputs, 0);

    auto * backend_ctx = (ggml_backend_meta_context *) backend->context;
    const bool use_k3_gather = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 &&
                                backend_ctx->k3_rank >= 0 &&
                                backend_ctx->k3_gather_topk_fn != nullptr);

    std::vector<ggml_backend_cuda_topk_f32_launch_pinned_t> launch_pinned_fns(n_jobs, nullptr);
    std::vector<ggml_backend_cuda_topk_f32_read_t>          read_fns(n_jobs, nullptr);
    std::vector<ggml_backend_cuda_topk_f32_launch_t>        launch_fns(n_jobs, nullptr);
    bool all_pinned = true;
    for (size_t i = 0; i < n_jobs; ++i) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(jobs[i].backend));
        launch_pinned_fns[i] = reg ? (ggml_backend_cuda_topk_f32_launch_pinned_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_topk_f32_launch_pinned") : nullptr;
        read_fns[i]          = reg ? (ggml_backend_cuda_topk_f32_read_t)          ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_topk_f32_read")          : nullptr;
        launch_fns[i]        = reg ? (ggml_backend_cuda_topk_f32_launch_t)        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_topk_f32_launch")        : nullptr;
        if (launch_pinned_fns[i] == nullptr || read_fns[i] == nullptr) {
            all_pinned = false;
        }
    }

    size_t launched = 0;
    bool local_launch_failed = false;
    for (size_t i = 0; i < n_jobs; ++i) {
        const bool ok = all_pinned
            ? launch_pinned_fns[i](jobs[i].backend, jobs[i].st, n_outputs, jobs[i].k_shard, jobs[i].vocab_offset)
            : (launch_fns[i] != nullptr && launch_fns[i](
                    jobs[i].backend, jobs[i].st, n_outputs, jobs[i].k_shard, jobs[i].vocab_offset,
                    shard_ids.data()  + i * n_items,
                    shard_vals.data() + i * n_items,
                    shard_nan.data()  + i * (size_t) n_outputs));
        if (!ok) {
            // Drain any already-launched async D2H copies before stack vectors go out of scope.
            for (size_t s = 0; s < launched; ++s) {
                ggml_backend_synchronize(jobs[s].backend);
            }
            if (!use_k3_gather) {
                return false;
            }
            local_launch_failed = true;
            break;
        }
        ++launched;
    }

    if (!local_launch_failed) {
        for (size_t i = 0; i < launched; ++i) {
            ggml_backend_synchronize(jobs[i].backend);
        }
        if (all_pinned) {
            for (size_t i = 0; i < launched; ++i) {
                if (!read_fns[i](
                        jobs[i].backend, n_outputs, jobs[i].k_shard,
                        shard_ids.data()  + i * n_items,
                        shard_vals.data() + i * n_items,
                        shard_nan.data()  + i * (size_t) n_outputs)) {
                    if (!use_k3_gather) {
                        return false;
                    }
                    local_launch_failed = true;
                    break;
                }
            }
        }
    }

    if (use_k3_gather) {
        std::vector<int32_t> local_ids((size_t) n_outputs * (size_t) k, -1);
        std::vector<float>   local_vals((size_t) n_outputs * (size_t) k, -INFINITY);
        std::vector<int32_t> local_nan((size_t) n_outputs, local_launch_failed ? 1 : 0);
        if (!local_launch_failed) {
            struct cand_t {
                int32_t id;
                float   val;
            };
            std::vector<cand_t> cands(n_jobs * (size_t) k);
            for (int r = 0; r < n_outputs; ++r) {
                int32_t nan_any = 0;
                for (size_t i = 0; i < n_jobs; ++i) {
                    nan_any |= shard_nan[i * (size_t) n_outputs + (size_t) r];
                }
                local_nan[(size_t) r] = nan_any;
                size_t m = 0;
                for (size_t i = 0; i < n_jobs; ++i) {
                    const int32_t * ids_p  = shard_ids.data()  + i * n_items + (size_t) r * k;
                    const float *   vals_p = shard_vals.data() + i * n_items + (size_t) r * k;
                    for (int c = 0; c < k; ++c) {
                        cands[m++] = { ids_p[c], vals_p[c] };
                    }
                }
                std::partial_sort(cands.begin(), cands.begin() + k, cands.begin() + m,
                    [](const cand_t & a, const cand_t & b) {
                        return a.val != b.val ? a.val > b.val : a.id < b.id;
                    });
                int32_t * dst_ids  = local_ids.data()  + (size_t) r * k;
                float *   dst_vals = local_vals.data() + (size_t) r * k;
                for (int c = 0; c < k; ++c) {
                    dst_ids[c]  = cands[c].id;
                    dst_vals[c] = cands[c].val;
                }
            }
        }
        std::vector<int32_t> global_nan((size_t) n_outputs, 0);
        if (!backend_ctx->k3_gather_topk_fn(
                backend_ctx->comm_ctx, n_outputs, k,
                local_ids.data(), local_vals.data(), local_nan.data(),
                out_ids, out_vals, global_nan.data())) {
            return false;
        }
        uint8_t ok_flag = 1;
        if (backend_ctx->k3_rank == 0) {
            for (int32_t nf : global_nan) {
                if (nf != 0) {
                    static int n_nan_warn = 0;
                    if (n_nan_warn < 8 || (n_nan_warn % 64) == 0) {
                        GGML_LOG_WARN("[META_K3_TOPK] NaN detected in logits top-k (n_outputs=%d, k=%d, count=%d)\n",
                                      n_outputs, k, n_nan_warn + 1);
                    }
                    ++n_nan_warn;
                    ok_flag = 0;
                    break;
                }
            }
            if (ok_flag != 0 && min_p_floor > 0.0f && k < tensor->ne[0]) {
                const float log_min_p = logf(min_p_floor);
                for (int r = 0; r < n_outputs; ++r) {
                    const float * rv = out_vals + (size_t) r * k;
                    if (!std::isfinite(rv[0]) || rv[k - 1] >= rv[0] + log_min_p) {
                        ok_flag = 0;
                        break;
                    }
                }
            }
        }
        if (backend_ctx->k3_broadcast_bytes_fn != nullptr) {
            if (!backend_ctx->k3_broadcast_bytes_fn(backend_ctx->comm_ctx, &ok_flag, 1, 0)) {
                return false;
            }
        }
        return ok_flag != 0;
    }

    for (int32_t nf : shard_nan) {
        if (nf != 0) {
            return false;
        }
    }

    struct cand_t {
        int32_t id;
        float   val;
    };
    std::vector<cand_t> cands(n_jobs * (size_t) k);
    for (int r = 0; r < n_outputs; ++r) {
        size_t m = 0;
        for (size_t i = 0; i < n_jobs; ++i) {
            const int32_t * ids_p  = shard_ids.data()  + i * n_items + (size_t) r * k;
            const float *   vals_p = shard_vals.data() + i * n_items + (size_t) r * k;
            for (int c = 0; c < k; ++c) {
                cands[m++] = { ids_p[c], vals_p[c] };
            }
        }
        std::partial_sort(cands.begin(), cands.begin() + k, cands.begin() + m,
            [](const cand_t & a, const cand_t & b) {
                return a.val != b.val ? a.val > b.val : a.id < b.id;
            });
        int32_t * dst_ids  = out_ids  + (size_t) r * k;
        float *   dst_vals = out_vals + (size_t) r * k;
        for (int c = 0; c < k; ++c) {
            dst_ids[c]  = cands[c].id;
            dst_vals[c] = cands[c].val;
        }
    }

    if (min_p_floor > 0.0f && k < tensor->ne[0]) {
        const float log_min_p = logf(min_p_floor);
        for (int r = 0; r < n_outputs; ++r) {
            const float * rv = out_vals + (size_t) r * k;
            if (!std::isfinite(rv[0]) || rv[k - 1] >= rv[0] + log_min_p) {
                return false;
            }
        }
    }

    return true;
}

void ggml_backend_meta_graph_preprocess(ggml_backend_t meta_backend, const struct ggml_cgraph * graph) {
    if (!ggml_backend_is_meta(meta_backend) || graph == nullptr || graph->n_nodes == 0) {
        return;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    struct job_t {
        ggml_backend_dev_t dev;
        ggml_backend_dev_graph_preprocess_t fn;
    };
    std::vector<job_t> jobs;
    jobs.reserve(backend_ctx->backend_configs.size());
    for (const auto & bc : backend_ctx->backend_configs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(bc.backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto fn = reg ? (ggml_backend_dev_graph_preprocess_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_graph_preprocess") : nullptr;
        if (fn != nullptr) {
            jobs.push_back({ dev, fn });
        }
    }
    if (jobs.empty()) {
        return;
    }
    if (jobs.size() == 1) {
        jobs[0].fn(jobs[0].dev, graph);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(jobs.size());
    for (const auto & job : jobs) {
        threads.emplace_back([job, graph]() {
            job.fn(job.dev, graph);
        });
    }
    for (auto & th : threads) {
        th.join();
    }
}

bool ggml_backend_meta_async_host_copies_eager(ggml_backend_t backend) {
    if (!ggml_backend_is_meta(backend)) {
        return false;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    if (backend_ctx->cork_fns.empty()) {
        return false;
    }
    for (auto fn : backend_ctx->cork_fns) {
        if (fn == nullptr) {
            return false;
        }
    }
    return true;
}

void ggml_backend_meta_cork(ggml_backend_t backend) {
    if (!ggml_backend_is_meta(backend)) {
        return;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    for (size_t j = 0; j < backend_ctx->backend_configs.size(); j++) {
        if (backend_ctx->cork_fns[j]) {
            backend_ctx->cork_fns[j](backend_ctx->backend_configs[j].backend);
        }
    }
}

void ggml_backend_meta_uncork(ggml_backend_t backend) {
    if (!ggml_backend_is_meta(backend)) {
        return;
    }
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    for (size_t j = 0; j < backend_ctx->backend_configs.size(); j++) {
        if (backend_ctx->uncork_fns[j]) {
            backend_ctx->uncork_fns[j](backend_ctx->backend_configs[j].backend);
        }
    }
}
