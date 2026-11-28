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

// hip-abi-check.h: the registration of every add-on HIP kernel against its compiled code object's arguments.

#include "hip-abi-check.h"

#include "ggml-impl.h"
#include "hip/hip-code-objects.h"
#include "kernels/hrx_kernel_ids.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <utility>

#ifndef GGML_HRX_HIP_ADDON_TARGETS
#    define GGML_HRX_HIP_ADDON_TARGETS ""
#endif

namespace ggml::hrx {
namespace {

struct RecordedKernel {
    std::string name;
    std::string code_object;
    size_t      bindings          = 0;
    size_t      launch_parameters = 0;
};

std::mutex                  g_mutex;
std::vector<RecordedKernel> g_recorded;

// ---- a minimal MessagePack reader (the AMDGPU metadata note, code object v3 and later) -----------------------

struct Msg {
    enum Kind { Nil, Bool, Int, Float, Str, Bin, Array, Map } kind = Nil;
    int64_t                         i = 0;
    std::string                     s;
    std::vector<Msg>                items;  // Array; Map as key, value, key, value, ...
};

class MsgReader {
  public:
    MsgReader(const uint8_t * data, size_t size) : p_(data), end_(data + size) {}

    bool read(Msg & out, int depth = 0) {
        if (depth > 32 || p_ >= end_) {
            return false;
        }
        const uint8_t b = *p_++;
        if (b <= 0x7f) {
            out.kind = Msg::Int, out.i = b;
            return true;
        }
        if (b >= 0xe0) {
            out.kind = Msg::Int, out.i = static_cast<int8_t>(b);
            return true;
        }
        if ((b & 0xf0) == 0x80) {
            return read_map(out, b & 0x0f, depth);
        }
        if ((b & 0xf0) == 0x90) {
            return read_array(out, b & 0x0f, depth);
        }
        if ((b & 0xe0) == 0xa0) {
            return read_bytes(out, Msg::Str, b & 0x1f);
        }
        uint64_t n = 0;
        switch (b) {
            case 0xc0: out.kind = Msg::Nil; return true;
            case 0xc2: out.kind = Msg::Bool, out.i = 0; return true;
            case 0xc3: out.kind = Msg::Bool, out.i = 1; return true;
            case 0xc4: return be(1, n) && read_bytes(out, Msg::Bin, n);
            case 0xc5: return be(2, n) && read_bytes(out, Msg::Bin, n);
            case 0xc6: return be(4, n) && read_bytes(out, Msg::Bin, n);
            case 0xca: out.kind = Msg::Float; return be(4, n);
            case 0xcb: out.kind = Msg::Float; return be(8, n);
            case 0xcc: out.kind = Msg::Int; return be(1, n) && set_int(out, n);
            case 0xcd: out.kind = Msg::Int; return be(2, n) && set_int(out, n);
            case 0xce: out.kind = Msg::Int; return be(4, n) && set_int(out, n);
            case 0xcf: out.kind = Msg::Int; return be(8, n) && set_int(out, n);
            case 0xd0: out.kind = Msg::Int; return be(1, n) && (out.i = static_cast<int8_t>(n), true);
            case 0xd1: out.kind = Msg::Int; return be(2, n) && (out.i = static_cast<int16_t>(n), true);
            case 0xd2: out.kind = Msg::Int; return be(4, n) && (out.i = static_cast<int32_t>(n), true);
            case 0xd3: out.kind = Msg::Int; return be(8, n) && (out.i = static_cast<int64_t>(n), true);
            case 0xd9: return be(1, n) && read_bytes(out, Msg::Str, n);
            case 0xda: return be(2, n) && read_bytes(out, Msg::Str, n);
            case 0xdb: return be(4, n) && read_bytes(out, Msg::Str, n);
            case 0xdc: return be(2, n) && read_array(out, n, depth);
            case 0xdd: return be(4, n) && read_array(out, n, depth);
            case 0xde: return be(2, n) && read_map(out, n, depth);
            case 0xdf: return be(4, n) && read_map(out, n, depth);
            default: return false;  // ext types: not in AMDGPU metadata
        }
    }

  private:
    bool be(int bytes, uint64_t & n) {
        if (end_ - p_ < bytes) {
            return false;
        }
        n = 0;
        for (int k = 0; k < bytes; ++k) {
            n = (n << 8) | *p_++;
        }
        return true;
    }

    static bool set_int(Msg & out, uint64_t n) {
        out.i = static_cast<int64_t>(n);
        return true;
    }

    bool read_bytes(Msg & out, Msg::Kind kind, uint64_t n) {
        if (static_cast<uint64_t>(end_ - p_) < n) {
            return false;
        }
        out.kind = kind;
        out.s.assign(reinterpret_cast<const char *>(p_), static_cast<size_t>(n));
        p_ += n;
        return true;
    }

    bool read_array(Msg & out, uint64_t n, int depth) {
        if (static_cast<uint64_t>(end_ - p_) < n) {  // every element takes at least one byte
            return false;
        }
        out.kind = Msg::Array;
        out.items.resize(static_cast<size_t>(n));
        for (Msg & item : out.items) {
            if (!read(item, depth + 1)) {
                return false;
            }
        }
        return true;
    }

    bool read_map(Msg & out, uint64_t n, int depth) {
        if (static_cast<uint64_t>(end_ - p_) < 2 * n) {
            return false;
        }
        out.kind = Msg::Map;
        out.items.resize(static_cast<size_t>(2 * n));
        for (Msg & item : out.items) {
            if (!read(item, depth + 1)) {
                return false;
            }
        }
        return true;
    }

    const uint8_t * p_;
    const uint8_t * end_;
};

const Msg * map_get(const Msg & map, const char * key) {
    if (map.kind != Msg::Map) {
        return nullptr;
    }
    for (size_t k = 0; k + 1 < map.items.size(); k += 2) {
        if (map.items[k].kind == Msg::Str && map.items[k].s == key) {
            return &map.items[k + 1];
        }
    }
    return nullptr;
}

// ---- the AMDGPU metadata note of a raw ELF64 code object -----------------------------------------------------

template <typename T> bool load(const uint8_t * data, size_t size, size_t offset, T & out) {
    if (offset > size || size - offset < sizeof(T)) {
        return false;
    }
    std::memcpy(&out, data + offset, sizeof(T));
    return true;
}

// Fills |metadata| from the NT_AMDGPU_METADATA (32) note named "AMDGPU". Returns an error, empty on success.
std::string read_amdgpu_metadata(const uint8_t * data, size_t size, Msg & metadata) {
    if (size < 64 || std::memcmp(data, "\x7f" "ELF", 4) != 0 || data[4] != 2 /* ELFCLASS64 */ ||
        data[5] != 1 /* little endian */) {
        return "not a little-endian ELF64 code object";
    }
    uint64_t shoff = 0;
    uint16_t shentsize = 0, shnum = 0;
    if (!load(data, size, 0x28, shoff) || !load(data, size, 0x3a, shentsize) || !load(data, size, 0x3c, shnum) ||
        shentsize < 64) {
        return "bad ELF header";
    }
    for (uint16_t s = 0; s < shnum; ++s) {
        const size_t sh   = static_cast<size_t>(shoff) + static_cast<size_t>(s) * shentsize;
        uint32_t     type = 0;
        uint64_t     off = 0, len = 0;
        if (!load(data, size, sh + 4, type) || !load(data, size, sh + 24, off) || !load(data, size, sh + 32, len)) {
            return "bad ELF section header";
        }
        if (type != 7 /* SHT_NOTE */ || off > size || len > size - off) {
            continue;
        }
        size_t pos = static_cast<size_t>(off);
        const size_t end = static_cast<size_t>(off + len);
        while (pos + 12 <= end) {
            uint32_t namesz = 0, descsz = 0, ntype = 0;
            load(data, size, pos, namesz);
            load(data, size, pos + 4, descsz);
            load(data, size, pos + 8, ntype);
            const size_t name_at = pos + 12;
            const size_t desc_at = name_at + ((static_cast<size_t>(namesz) + 3) & ~size_t(3));
            const size_t next    = desc_at + ((static_cast<size_t>(descsz) + 3) & ~size_t(3));
            if (desc_at > end || descsz > end - desc_at) {
                break;
            }
            if (ntype == 32 && namesz == 7 && std::memcmp(data + name_at, "AMDGPU", 7) == 0) {
                MsgReader reader(data + desc_at, descsz);
                if (!reader.read(metadata)) {
                    return "unreadable AMDGPU metadata note";
                }
                return {};
            }
            pos = next;
        }
    }
    return "no AMDGPU metadata note";
}

std::vector<std::string> targets() {
    std::vector<std::string> out;
    std::string              list = GGML_HRX_HIP_ADDON_TARGETS;
    size_t                   start = 0;
    while (start <= list.size()) {
        const size_t stop = list.find(',', start);
        std::string  item = list.substr(start, stop == std::string::npos ? std::string::npos : stop - start);
        if (!item.empty()) {
            out.push_back(item);
        }
        if (stop == std::string::npos) {
            break;
        }
        start = stop + 1;
    }
    return out;
}

void check_one(const RecordedKernel & kernel, const char * target, std::vector<std::string> & errors) {
    const std::string where = "hip kernel " + kernel.name + " (" + kernel.code_object + ", " +
                              (target != nullptr ? target : "any target") + ")";
    size_t       size = 0;
    const void * data = hip_code_object_data(kernel.code_object.c_str(), target, &size);
    if (data == nullptr) {
        errors.push_back(where + ": no embedded code object");
        return;
    }
    Msg               metadata;
    const std::string error = read_amdgpu_metadata(static_cast<const uint8_t *>(data), size, metadata);
    if (!error.empty()) {
        errors.push_back(where + ": " + error);
        return;
    }
    const Msg * kernels = map_get(metadata, "amdhsa.kernels");
    const Msg * found   = nullptr;
    if (kernels != nullptr && kernels->kind == Msg::Array) {
        for (const Msg & k : kernels->items) {
            const Msg * name   = map_get(k, ".name");
            const Msg * symbol = map_get(k, ".symbol");
            if ((name != nullptr && name->s == kernel.name) || (symbol != nullptr && symbol->s == kernel.name + ".kd")) {
                found = &k;
                break;
            }
        }
    }
    if (found == nullptr) {
        errors.push_back(where + ": the code object has no kernel of that name");
        return;
    }
    size_t      buffers = 0, by_value = 0, bytes = 0;
    const Msg * args    = map_get(*found, ".args");
    if (args != nullptr && args->kind == Msg::Array) {
        for (size_t a = 0; a < args->items.size(); ++a) {
            const Msg * kind = map_get(args->items[a], ".value_kind");
            const Msg * sz   = map_get(args->items[a], ".size");
            if (kind == nullptr || kind->kind != Msg::Str || sz == nullptr || sz->kind != Msg::Int) {
                errors.push_back(where + ": argument " + std::to_string(a) + " has no .value_kind or .size");
                return;
            }
            if (kind->s.rfind("hidden_", 0) == 0) {
                continue;
            }
            if (kind->s == "global_buffer") {
                ++buffers;
            } else if (kind->s == "by_value") {
                ++by_value;
                bytes += static_cast<size_t>(sz->i);
            } else {
                errors.push_back(where + ": argument " + std::to_string(a) + " is a " + kind->s +
                                 ", which the HRX loader cannot pass");
                return;
            }
        }
    }
    if (buffers != kernel.bindings || by_value != kernel.launch_parameters || bytes != 4 * kernel.launch_parameters) {
        errors.push_back(where + ": registered with " + std::to_string(kernel.bindings) + " bindings and " +
                         std::to_string(kernel.launch_parameters) + " launch parameters (" +
                         std::to_string(4 * kernel.launch_parameters) + " constant bytes), but the code object takes " +
                         std::to_string(buffers) + " buffers and " + std::to_string(by_value) +
                         " by-value arguments (" + std::to_string(bytes) + " bytes)");
    }
}

// The kernel names of one embedded code object's AMDGPU metadata (.name, and .symbol without ".kd").
std::string code_object_kernel_names(const char * stem, const char * target, std::set<std::string> & names) {
    size_t       size = 0;
    const void * data = hip_code_object_data(stem, target, &size);
    if (data == nullptr) {
        return "no embedded code object";
    }
    Msg               metadata;
    const std::string error = read_amdgpu_metadata(static_cast<const uint8_t *>(data), size, metadata);
    if (!error.empty()) {
        return error;
    }
    const Msg * kernels = map_get(metadata, "amdhsa.kernels");
    if (kernels != nullptr && kernels->kind == Msg::Array) {
        for (const Msg & k : kernels->items) {
            const Msg * name   = map_get(k, ".name");
            const Msg * symbol = map_get(k, ".symbol");
            if (name != nullptr && name->kind == Msg::Str) {
                names.insert(name->s);
            }
            if (symbol != nullptr && symbol->kind == Msg::Str && symbol->s.size() > 3 &&
                symbol->s.compare(symbol->s.size() - 3, 3, ".kd") == 0) {
                names.insert(symbol->s.substr(0, symbol->s.size() - 3));
            }
        }
    }
    return {};
}

}  // namespace

std::vector<std::string> hip_kernel_id_mismatches() {
    // kernels/hrx_kernel_ids.h: the id of every manifest row (kernels/hrx_kernel_names.txt) - what
    // addon_kernel_id() returns for that kernel's readable name - must be a kernel of its own code object, for
    // every target the build embeds. A row whose code object is not embedded at all is skipped: the dispatcher
    // never registers its kernels (the matchers test hip_code_object_embedded first).
    std::vector<std::string>                                             errors;
    const std::vector<std::string>                                       list = targets();
    std::map<std::pair<std::string, std::string>, std::set<std::string>> cache;
    for (size_t i = 0; i < detail::kKernelIdCount; ++i) {
        const detail::KernelId & row = detail::kKernelIds[i];
        if (i > 0 && detail::kKernelIds[i - 1].key > row.key) {
            errors.push_back(std::string("kernel id table not sorted at ") + row.id);
        }
        if (!hip_code_object_embedded(row.code_object)) {
            continue;
        }
        std::vector<std::string> wanted = list;
        if (wanted.empty()) {
            wanted.emplace_back();
        }
        for (const std::string & target : wanted) {
            const auto key = std::make_pair(std::string(row.code_object), target);
            auto       it  = cache.find(key);
            if (it == cache.end()) {
                std::set<std::string> names;
                const std::string     error =
                    code_object_kernel_names(row.code_object, target.empty() ? nullptr : target.c_str(), names);
                if (!error.empty()) {
                    errors.push_back(std::string("code object ") + row.code_object + " (" +
                                     (target.empty() ? "any target" : target) + "): " + error);
                }
                it = cache.emplace(key, std::move(names)).first;
            }
            if (it->second.count(row.id) == 0) {
                errors.push_back(std::string("kernel id ") + row.id + " (" + row.code_object + ", " +
                                 (target.empty() ? "any target" : target) + "): not in the code object");
            }
        }
    }
    return errors;
}

void register_checked_hip_kernel(const HipKernel & kernel) {
    // A HipKernel is an aggregate whose LAST member is launch, so an initialiser list that stops one member
    // short leaves it nullptr and registration still succeeds. check_hip_kernel_abis() compares binding,
    // parameter and constant counts but never launch, so the mistake surfaced as
    // "HIP kernel <name> is not registered" (hip-kernel-loader.cpp:40) on the first dispatch that reached the
    // kernel (engine#1618: an add-on 91 commits stale reported it for a Q8_0 matmul at ubatch >= 256, and was
    // diagnosed as a flash-attention defect). A kernel with no launch function can never dispatch.
    // The name is the code object's opaque id (hrx-kernel-ids.h translates before calling in) and there is no
    // id -> readable-name table, so name the code object too: it narrows the search to one .hip file.
    if (kernel.launch == nullptr) {
        GGML_ABORT("ggml_hrx: HIP kernel %s of code object '%s' is registered without a launch function - its "
                   "HipKernel initialiser list is one member short (the struct last member is launch)",
                   kernel.name != nullptr && kernel.name[0] != '\0' ? kernel.name : "<unnamed>",
                   kernel.code_object != nullptr && kernel.code_object[0] != '\0' ? kernel.code_object : "<none>");
    }
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        bool                        seen = false;
        for (const RecordedKernel & r : g_recorded) {
            seen = seen || r.name == kernel.name;
        }
        if (!seen) {
            g_recorded.push_back({ kernel.name, kernel.code_object, kernel.bindings.size(), kernel.launch_parameters.size() });
        }
    }
    register_hip_kernel(kernel);
}

std::vector<std::string> hip_kernel_abi_mismatches() {
    std::vector<RecordedKernel> recorded;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        recorded = g_recorded;
    }
    std::vector<std::string>       errors;
    const std::vector<std::string> list = targets();
    for (const RecordedKernel & kernel : recorded) {
        if (list.empty()) {
            check_one(kernel, nullptr, errors);
        }
        for (const std::string & target : list) {
            check_one(kernel, target.c_str(), errors);
        }
    }
    return errors;
}

void check_hip_kernel_abis() {
    static std::once_flag once;
    std::call_once(once, [] {
        const std::vector<std::string> errors = hip_kernel_abi_mismatches();
        size_t                         count  = 0;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            count = g_recorded.size();
        }
        const auto                     t0        = std::chrono::steady_clock::now();
        const std::vector<std::string> id_errors = hip_kernel_id_mismatches();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!id_errors.empty()) {
            for (const std::string & error : id_errors) {
                GGML_LOG_ERROR("ggml_hrx: HIP add-on kernel id: %s\n", error.c_str());
            }
            GGML_ABORT("ggml_hrx: %zu HIP add-on kernel name(s) do not resolve to a symbol of their code object "
                       "(see above): kernels/hrx_kernel_ids.h and the embedded code objects disagree",
                       id_errors.size());
        }
        if (errors.empty()) {
            GGML_LOG_INFO("ggml_hrx: HIP add-on ABI check: %zu kernels match their code objects; "
                          "%zu kernel ids resolve (%.0f us)\n", count, detail::kKernelIdCount, us);
            return;
        }
        for (const std::string & error : errors) {
            GGML_LOG_ERROR("ggml_hrx: HIP add-on ABI mismatch: %s\n", error.c_str());
        }
        GGML_ABORT("ggml_hrx: %zu HIP kernel registration(s) do not match their compiled code objects (see above); "
                   "every dispatch of such a kernel would fail with \"compiled ABI does not match manifest\"",
                   errors.size());
    });
}

}  // namespace ggml::hrx
