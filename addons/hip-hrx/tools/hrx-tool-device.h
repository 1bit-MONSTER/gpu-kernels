// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The tools' one device, on either HRX SDK.
//
// The standalone benches and checks in this directory were written against the process-global HRX API
// (hrx_gpu_initialize / hrx_gpu_device_get / hrx_gpu_shutdown, streams and synchronous copies on a device).
// hrx-system 5fbb30ba84 ("[HRX] Replace global accelerator lifecycle with owned groups", engine #3809) removed
// the global lifecycle: devices come from a runtime-owned group, and streams and synchronous copies take a
// queue. This header keeps the tools' call sites unchanged on both SDKs:
//
//   - the old SDK (no hrx_device.h): nothing is redefined, the tools call the API they were written for;
//   - the owned-group SDK: the calls below are mapped onto one process-wide runtime/group/device/queue.
//
//   old call (kept at the call sites)                  owned-group SDK
//   hrx_gpu_initialize(flags)                          hrx_runtime_create + query "amdgpu" + hrx_device_group_create
//   hrx_gpu_device_get(i, &device)                     the i-th device of that group (only 0 is used here)
//   hrx_gpu_shutdown()                                 release queue, device, group, runtime (returns OK)
//   hrx_stream_create(device, flags, &s)               hrx_stream_create(<device's queue>, flags, &s)
//   hrx_synchronous_h2d(device, host, buf, off, n)     hrx_synchronous_h2d_linear(<device's queue>, host, buf, off, n)
//   hrx_synchronous_d2h(device, buf, off, host, n)     hrx_synchronous_d2h_linear(<device's queue>, buf, off, host, n)
//   hrx_stream_synchronize(s)                          hrx_stream_synchronize(s, HRX_WAIT_FLAG_NONE)
//
// The queue is family 0, ordinal 0 of the device: the provisioned compute queue (dispatch and transfer roles),
// the same one ggml-hrx's own device setup uses. HRX_WAIT_FLAG_NONE is "blocking notifications without active
// observation", which is what the old one-argument synchronize did.

#pragma once

#include "hrx_runtime.h"

#if defined(__has_include)
#    if __has_include("hrx_device.h")
#        define HRX_TOOL_OWNED_GROUP_SDK 1
#    endif
#endif

#if defined(HRX_TOOL_OWNED_GROUP_SDK)

#    include <cstring>
#    include <vector>

namespace hrx_tool {

struct OwnedDevice {
    hrx_runtime_t      runtime = nullptr;
    hrx_device_group_t group   = nullptr;
    hrx_device_t       device  = nullptr;
    hrx_queue_t        queue   = nullptr;
};

inline OwnedDevice & owned() {
    static OwnedDevice d;
    return d;
}

inline void release_owned() {
    OwnedDevice & d = owned();
    if (d.queue != nullptr) {
        hrx_queue_release(d.queue);
    }
    if (d.device != nullptr) {
        hrx_device_release(d.device);
    }
    if (d.group != nullptr) {
        hrx_device_group_release(d.group);
    }
    if (d.runtime != nullptr) {
        hrx_runtime_release(d.runtime);
    }
    d = OwnedDevice{};
}

inline hrx_status_t gpu_initialize(uint32_t /*flags*/) {
    OwnedDevice & d = owned();
    if (d.device != nullptr) {
        return hrx_ok_status();
    }
    hrx_status_t status = hrx_runtime_create(nullptr, hrx_host_allocator_system(), &d.runtime);
    if (!hrx_status_is_ok(status)) {
        d.runtime = nullptr;
        return status;
    }
    size_t              info_count = 0;
    hrx_device_info_t * infos      = nullptr;
    status = hrx_runtime_query_available_devices(d.runtime, "amdgpu", hrx_host_allocator_system(), &info_count, &infos);
    if (!hrx_status_is_ok(status)) {
        release_owned();
        return status;
    }
    std::vector<hrx_device_create_params_t> params;
    for (size_t i = 0; i < info_count; ++i) {
        const size_t n = infos[i].uri != nullptr ? std::strlen(infos[i].uri) : 0;
        if (n != 0 && infos[i].uri[n - 1] != '/') {  // "amdgpu://" alone selects nothing
            params.push_back({ infos[i].uri, HRX_WAIT_FLAG_NONE });
        }
    }
    if (params.empty()) {
        hrx_host_allocator_free(hrx_host_allocator_system(), infos);
        release_owned();
        return hrx_make_status(HRX_STATUS_NOT_FOUND, "no AMD GPU endpoint in the HRX inventory");
    }
    // The group borrows the URIs for the duration of the call only.
    status = hrx_device_group_create(d.runtime, params.size(), params.data(), &d.group);
    hrx_host_allocator_free(hrx_host_allocator_system(), infos);
    if (!hrx_status_is_ok(status)) {
        d.group = nullptr;
        release_owned();
        return status;
    }
    d.device = hrx_device_group_get_device(d.group, 0);
    if (d.device == nullptr) {
        release_owned();
        return hrx_make_status(HRX_STATUS_NOT_FOUND, "the HRX device group has no device 0");
    }
    hrx_device_retain(d.device);
    d.queue = hrx_device_get_queue(d.device, 0, 0);
    if (d.queue != nullptr) {
        hrx_queue_retain(d.queue);
    } else {
        status = hrx_queue_acquire(d.device, 0, nullptr, &d.queue);
        if (!hrx_status_is_ok(status)) {
            d.queue = nullptr;
            release_owned();
            return status;
        }
    }
    return hrx_ok_status();
}

inline hrx_status_t gpu_shutdown() {
    release_owned();
    return hrx_ok_status();
}

inline hrx_status_t gpu_device_get(int index, hrx_device_t * out_device) {
    OwnedDevice & d = owned();
    if (index != 0 || d.device == nullptr) {
        return hrx_make_status(HRX_STATUS_NOT_FOUND, "hrx_gpu_device_get: only device 0 after hrx_gpu_initialize");
    }
    *out_device = d.device;
    return hrx_ok_status();
}

// Every tool here uses one device, so the device argument names that device and its queue.
inline hrx_queue_t queue_of(hrx_device_t /*device*/) {
    return owned().queue;
}

inline hrx_status_t stream_create(hrx_device_t device, uint32_t flags, hrx_stream_t * out_stream) {
    return hrx_stream_create(queue_of(device), flags, out_stream);
}

inline hrx_status_t synchronous_h2d(hrx_device_t device, const void * host, hrx_buffer_t dst, size_t dst_offset,
                                    size_t size) {
    return hrx_synchronous_h2d_linear(queue_of(device), host, dst, dst_offset, size);
}

inline hrx_status_t synchronous_d2h(hrx_device_t device, hrx_buffer_t src, size_t src_offset, void * host,
                                    size_t size) {
    return hrx_synchronous_d2h_linear(queue_of(device), src, src_offset, host, size);
}

inline hrx_status_t stream_synchronize(hrx_stream_t stream) {
    return hrx_stream_synchronize(stream, HRX_WAIT_FLAG_NONE);
}

}  // namespace hrx_tool

// Defined after the wrappers, so the wrappers above call the real functions.
#    define hrx_gpu_initialize(flags)                   ::hrx_tool::gpu_initialize(flags)
#    define hrx_gpu_device_get(index, out)              ::hrx_tool::gpu_device_get((index), (out))
#    define hrx_gpu_shutdown()                          ::hrx_tool::gpu_shutdown()
#    define hrx_stream_create(device, flags, out)       ::hrx_tool::stream_create((device), (flags), (out))
#    define hrx_synchronous_h2d(device, host, dst, offset, size) \
        ::hrx_tool::synchronous_h2d((device), (host), (dst), (offset), (size))
#    define hrx_synchronous_d2h(device, src, offset, host, size) \
        ::hrx_tool::synchronous_d2h((device), (src), (offset), (host), (size))
#    define hrx_stream_synchronize(stream)              ::hrx_tool::stream_synchronize(stream)

#endif  // HRX_TOOL_OWNED_GROUP_SDK
