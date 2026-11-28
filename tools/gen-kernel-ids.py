#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""gen-kernel-ids: opaque ids for the add-on's code-object kernel symbols.

Every `extern "C" __global__` kernel in `kernels/*.hip` gets a build id `k_<12 hex of sha256(salt:name)>`, so a
shipped code object's AMDGPU metadata no longer spells out the kernel set. The ids are compiled into the add-on
twice from the same generated header: as the symbols the kernels are compiled with (`HRX_SYM(name)`) and as the
name -> id table the dispatcher uses to keep naming kernels by their readable name (`addon_kernel_id`).

  tools/gen-kernel-ids.py                          # regenerate the headers from the manifest
  tools/gen-kernel-ids.py --map OUT/KERNEL-IDS.map # ... and write the per-build map (never shipped)
  tools/gen-kernel-ids.py --objects DIR --write-manifest FILE
                                                   # rebuild the manifest from built code objects (bootstrap:
                                                   # objects built from sources that still use readable names)
  tools/gen-kernel-ids.py --check                  # fail when a checked-in header is stale

The manifest (`kernels/hrx_kernel_names.txt`) is the source of truth: one `<kernel name> <code object stem>` per
line, sorted by name (a kernel two code objects define has a line for each). Adding a kernel to a `.hip` without adding its line here fails the build (no
`HRX_ID_<name>`), fails `tools/check.sh` (the ids of the built code objects must equal the manifest's, object by
object) and fails the add-on's load-time check (every manifest id must be in its embedded code object).

Outputs:
  kernels/hrx_kernel_ids.h      HRX_SYM + the (hash of name) -> (id, code object) table, binary-searched by
                                addon_kernel_id() (constexpr: a literal translates at compile time); the
                                table holds no readable name
  kernels/hrx_kernel_aliases.h  test tools only: `#define <name> <id>` for every kernel, so a harness that calls a
                                kernel by its readable name links against the id-compiled code; never included by
                                a kernel or a matcher
"""

import argparse
import contextlib
import glob
import hashlib
import io
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ADDON = os.path.join(HERE, "..", "addons", "hip-hrx")
KERNELS = os.path.join(ADDON, "kernels")
MANIFEST = os.path.join(KERNELS, "hrx_kernel_names.txt")
HEADER = os.path.join(KERNELS, "hrx_kernel_ids.h")
ALIASES = os.path.join(KERNELS, "hrx_kernel_aliases.h")

# One salt per release: rebuilds of the same release produce the same ids, a new release rotates them. The values
# themselves are in the manifest-derived header, so this only has to be stable for the tree it was generated in.
SALT = "hrx-2026-10-24"

NOTICE = """// Copyright 2026 bong-water-water-bong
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
"""


def kernel_id(name: str) -> str:
    return "k_" + hashlib.sha256(f"{SALT}:{name}".encode()).hexdigest()[:12]


def name_key(name: str) -> int:
    """FNV-1a 64 of the readable name: the table's lookup key (kernel_name_key() in the header computes the same),
    so the shipped library carries no name -> id table."""
    h = 0xCBF29CE484222325
    for b in name.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def read_manifest(path: str):
    """[(name, stem)] in file order."""
    rows = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise SystemExit(f"FAIL: {path}:{n}: want '<kernel name> <code object stem>', got {line!r}")
            rows.append((parts[0], parts[1]))
    return rows


# amdhsa metadata is msgpack: each kernel object carries ".name" and ".symbol" (<name>.kd) as fixstr/str8.
def object_kernel_names(path: str):
    data = open(path, "rb").read()
    names = []
    for m in re.finditer(rb"\xa7\.symbol", data):
        p = m.end()
        b = data[p]
        if 0xA0 <= b <= 0xBF:
            n, p = b & 0x1F, p + 1
        elif b == 0xD9:
            n, p = data[p + 1], p + 2
        else:
            continue
        sym = data[p:p + n].decode("latin-1")
        if sym.endswith(".kd"):
            names.append(sym[:-3])
    return sorted(set(names))


def render_header(rows, salt_fingerprint):
    defines = "".join(f"#define HRX_ID_{n} {kernel_id(n)}\n" for n in sorted({n for n, _ in rows}))
    keyed = sorted((name_key(n), kernel_id(n), s) for n, s in rows)
    table = "".join(f'    {{ 0x{k:016x}ULL, "{i}", "{s}" }},\n' for k, i, s in keyed)
    return f"""{NOTICE}//
// GENERATED by tools/gen-kernel-ids.py from kernels/hrx_kernel_names.txt - do not edit.
// Salt fingerprint {salt_fingerprint}; {len(rows)} kernels.
//
// Code objects must not carry readable kernel names: every `extern "C" __global__` in kernels/*.hip is compiled
// with HRX_SYM(<name>), which resolves to the id below, and the dispatcher translates a name it knows to the
// same id with addon_kernel_id(). The table is keyed by a 64-bit hash of the readable name, so it does not spell
// the names out itself; the map (name, id, code object) is written per build with --map and never ships.

#ifndef HRX_KERNEL_IDS_H
#define HRX_KERNEL_IDS_H

#include <cstddef>
#include <cstdint>

// Two levels so a name that is itself a macro (FA_KERNEL_NAME in fa_prompt_q8_body.inc) expands before it is
// pasted; a token paste in a kernel macro (moe_decode_mmid_##tag) is resolved by the enclosing macro first.
#define HRX_SYM_PRIM(N) HRX_ID_##N
#define HRX_SYM(N) HRX_SYM_PRIM(N)

{defines}
namespace ggml::hrx {{
namespace detail {{

struct KernelId {{
    uint64_t     key;          // kernel_name_key(readable name)
    const char * id;           // the code-object symbol
    const char * code_object;  // stem of the kernels/<stem>.hip that defines it
}};

// Sorted by key, so addon_kernel_id() is a binary search. A kernel that two code objects define
// (fa_decode_d128_v2u8 in fa_decode and fa_decode_q8) has one row per code object, with the same id.
inline constexpr KernelId kKernelIds[] = {{
{table}}};

inline constexpr size_t kKernelIdCount = sizeof(kKernelIds) / sizeof(kKernelIds[0]);

}}  // namespace detail

// FNV-1a 64 of a readable kernel name (tools/gen-kernel-ids.py name_key).
constexpr uint64_t kernel_name_key(const char * name) {{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (; *name != '\\0'; ++name) {{
        h = (h ^ static_cast<unsigned char>(*name)) * 0x100000001b3ULL;
    }}
    return h;
}}

// The code-object symbol of an add-on kernel. Constexpr, so `constexpr KernelCatalogRef k = hip_kernel_ref("name")`
// translates at compile time; at run time (names built from format tables) it is one hash of the name and a
// binary search over the table above (about log2({len(rows)}) compares). A name that is not an add-on kernel (a
// public one) passes through unchanged.
constexpr const char * addon_kernel_id(const char * symbol) {{
    const uint64_t key = kernel_name_key(symbol);
    size_t         lo  = 0;
    size_t         hi  = detail::kKernelIdCount;
    while (lo < hi) {{
        const size_t mid = lo + (hi - lo) / 2;
        if (detail::kKernelIds[mid].key == key) {{
            return detail::kKernelIds[mid].id;
        }}
        if (detail::kKernelIds[mid].key < key) {{
            lo = mid + 1;
        }} else {{
            hi = mid;
        }}
    }}
    return symbol;
}}

// The code object (the kernels/<stem>.hip stem) that defines |symbol|, or nullptr when |symbol| is not an
// add-on kernel. A harness that loads ONE code object has to know which one to load before it can look the
// export up by id, so it cannot derive this from addon_kernel_id() alone.
constexpr const char * addon_kernel_code_object(const char * symbol) {{
    const uint64_t key = kernel_name_key(symbol);
    size_t         lo  = 0;
    size_t         hi  = detail::kKernelIdCount;
    while (lo < hi) {{
        const size_t mid = lo + (hi - lo) / 2;
        if (detail::kKernelIds[mid].key == key) {{
            return detail::kKernelIds[mid].code_object;
        }}
        if (detail::kKernelIds[mid].key < key) {{
            lo = mid + 1;
        }} else {{
            hi = mid;
        }}
    }}
    return nullptr;
}}

}}  // namespace ggml::hrx

#endif  // HRX_KERNEL_IDS_H
"""


def render_aliases(rows, salt_fingerprint):
    defines = "".join(f"#define {n} HRX_ID_{n}\n" for n in sorted({n for n, _ in rows}))
    return f"""{NOTICE}//
// GENERATED by tools/gen-kernel-ids.py from kernels/hrx_kernel_names.txt - do not edit.
// Salt fingerprint {salt_fingerprint}; {len(rows)} kernels.
//
// TEST TOOLS ONLY. A harness that names a kernel by its readable name (an `extern "C"` declaration, a
// `name<<<...>>>` launch) includes this after any kernel source it compiles, and the name then refers to the
// id-compiled symbol. Never include it from a kernel or a matcher: it turns every kernel name into a macro.

#ifndef HRX_KERNEL_ALIASES_H
#define HRX_KERNEL_ALIASES_H

#include "hrx_kernel_ids.h"

{defines}
#endif  // HRX_KERNEL_ALIASES_H
"""


def dispatcher_kernel_names(addon_dir: str):
    """[(name, file, line)] of every addon kernel a dispatcher names, by the two call forms that can only mean an
    add-on kernel: register_checked_hip_kernel({ "<name>", ... }) and hip_kernel_ref("<name>").

    Why this exists (gpu-kernels#52): addon_kernel_id() passes a name it does not know through UNCHANGED, so a kernel
    that is missing from the manifest still compiles, still dispatches, and silently ships with a readable symbol. The
    fingerprint check catches it later, in code-object terms and only after a full build; this catches it at PR time, in
    the file that is wrong. Names reached only through macros/token pastes are out of scope here - the built objects are
    the authority for those, and the fingerprint check covers them.
    """
    found = []
    patterns = (r'register_checked_hip_kernel\(\s*\{\s*"([A-Za-z0-9_]+)"', r'hip_kernel_ref\(\s*"([A-Za-z0-9_]+)"')
    for path in sorted(glob.glob(os.path.join(addon_dir, "*.cpp"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                for pat in patterns:
                    for m in re.finditer(pat, line):
                        found.append((m.group(1), os.path.basename(path), n))
    return found


def kernel_source_text(addon_dir: str) -> str:
    """All `kernels/*.hip` text, concatenated: the authority for "does this kernel exist at all". Substring, so a
    name that only prefix-matches another one reads as present - the lenient direction, it only softens a message."""
    return "\n".join(open(p, encoding="utf-8", errors="replace").read()
                     for p in sorted(glob.glob(os.path.join(addon_dir, "kernels", "*.hip"))))


def check_dispatchers(addon_dir: str, manifest_path: str) -> int:
    """Every name a dispatcher passes to the two add-on call forms must be a manifest row - whatever it is called.

    No name-prefix filter: addon_kernel_id() passes ANY unknown name through unchanged, so the defect is the call
    form, not the spelling (gpu-kernels#54's `qsa_pool_blocks_f32` shipped a readable symbol through a check that
    only looked at `hrx_*`). A name with no `kernels/*.hip` source either is a missing row or does not exist, and
    the two need different fixes, so they are labelled apart.
    """
    known = {n for n, _ in read_manifest(manifest_path)}
    missing = [(n, f, line) for n, f, line in dispatcher_kernel_names(addon_dir) if n not in known]
    if not missing:
        # The sibling --check reports kernel-OBJECT entries, so a kernel that lives in two objects (fa_decode_d128_v2u8
        # in fa_decode and fa_decode_q8) makes the two totals differ by one. That has cost two investigations, both
        # mine, so the difference is named here instead of left to be counted again.
        rows = len(read_manifest(manifest_path))
        extra = f"; {rows - len(known)} row(s) are a second object for a kernel already named" if rows != len(known) else ""
        print(f"dispatchers name only manifest kernels ({len(known)} distinct names{extra})")
        return 0
    sources = kernel_source_text(addon_dir)
    nowhere = {n for n, _, _ in missing if n not in sources}
    print(f"FAIL: {len(missing)} dispatcher kernel name(s) missing from {os.path.basename(manifest_path)}:")
    for n, f, line in missing:
        hint = "   (no kernels/*.hip source either: the dispatcher names a kernel that does not exist)" \
            if n in nowhere else ""
        print(f"  {f}:{line}: {n}{hint}")
    print("  add the name to the manifest (and run this script) - until then it compiles to a READABLE symbol,")
    print("  which is what tools/fingerprint-check.py catches later and much less clearly.")
    return 1


def self_test() -> int:
    """A fixture per outcome, because two of the three cannot be produced on this tree: `--check-dispatchers` is
    verified against real trees when a PR claims it, but nothing in this repo holds a dispatcher naming a kernel
    that exists nowhere, and after #54 lands nothing holds a missing row either."""
    clean = {"d.cpp": 'hip_kernel_ref("qsa_thing");\n', "k.hip": "void qsa_thing(void) {}\n"}
    cases = [
        # label, dispatcher .cpp, kernels/*.hip, wanted rc, wanted substring
        ("clean", clean, 0, "only manifest kernels"),
        ("missing row (no hrx_ prefix)",
         {"d.cpp": 'hip_kernel_ref("qsa_pool_blocks_f32");\n', "k.hip": "void qsa_pool_blocks_f32(void) {}\n"},
         1, "qsa_pool_blocks_f32"),
        ("names nothing",
         {"d.cpp": 'register_checked_hip_kernel({ "ghost_kernel", nullptr });\n', "k.hip": ""},
         1, "does not exist"),
    ]
    bad = 0
    for label, files, want_rc, want_sub in cases:
        with tempfile.TemporaryDirectory() as tmp:
            addon = os.path.join(tmp, "addons")
            os.makedirs(os.path.join(addon, "kernels"))
            for name, text in files.items():
                sub = "kernels" if name.endswith(".hip") else ""
                with open(os.path.join(addon, sub, name), "w") as f:
                    f.write(text)
            manifest = os.path.join(addon, "kernels", "names.txt")
            with open(manifest, "w") as f:
                f.write("qsa_thing qsa_thing\n")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = check_dispatchers(addon, manifest)
            text = out.getvalue()
            ok = rc == want_rc and want_sub in text
            bad += not ok
            print(f"  {label}: {'ok' if ok else 'FAIL'}  (rc {rc}, wanted {want_rc}; wanted {want_sub!r} in output: "
                  f"{want_sub in text})")
    print("self-test %s" % ("passed" if not bad else f"FAILED: {bad} case(s)"))
    return 1 if bad else 0


def main(argv):
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--header", default=HEADER)
    ap.add_argument("--aliases", default=ALIASES)
    ap.add_argument("--addon", default=ADDON, help="add-on source dir the dispatcher check scans")
    ap.add_argument("--map", default=None, help="write the name -> id map here (build output; never shipped)")
    ap.add_argument("--objects", default=None, help="bootstrap: read kernel names from built code objects")
    ap.add_argument("--write-manifest", default=None, help="bootstrap: write the manifest here")
    ap.add_argument("--check", action="store_true", help="fail if a header is not what the manifest produces")
    ap.add_argument("--check-dispatchers", action="store_true",
                    help="fail if a dispatcher names an add-on kernel that is not in the manifest (gpu-kernels#52)")
    ap.add_argument("--self-test", action="store_true",
                    help="run the dispatcher check against fixtures: clean, missing row, and a name that exists nowhere")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    if args.objects:
        rows = set()
        for path in sorted(glob.glob(os.path.join(args.objects, "*.hsaco"))):
            stem = os.path.basename(path).split(".")[0]
            rows |= {(n, stem) for n in object_kernel_names(path)}
        rows = sorted(rows)
        if not rows:
            print(f"FAIL: no kernel names in {args.objects}")
            return 1
        out = args.write_manifest or args.manifest
        with open(out, "w") as f:
            f.write('# Copyright 2026 bong-water-water-bong' + "\n")
            f.write('# SPDX-License-Identifier: Apache-2.0' + "\n")
            f.write('#' + "\n")
            f.write('# Licensed under the Apache License, Version 2.0 (the "License");' + "\n")
            f.write('# you may not use this file except in compliance with the License.' + "\n")
            f.write('# You may obtain a copy of the License at' + "\n")
            f.write('#' + "\n")
            f.write('#     http://www.apache.org/licenses/LICENSE-2.0' + "\n")
            f.write('#' + "\n")
            f.write('# Unless required by applicable law or agreed to in writing, software' + "\n")
            f.write('# distributed under the License is distributed on an "AS IS" BASIS,' + "\n")
            f.write('# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.' + "\n")
            f.write('# See the License for the specific language governing permissions and' + "\n")
            f.write('# limitations under the License.' + "\n")
            f.write("# Kernel entry points of addons/hip-hrx/kernels/*.hip: '<kernel name> <code object stem>', sorted.\n")
            f.write("# Source of truth for kernels/hrx_kernel_ids.h (tools/gen-kernel-ids.py); tools/check.sh fails\n")
            f.write("# when the built code objects and this list disagree, so a new kernel must be added here.\n")
            for n, s in rows:
                f.write(f"{n} {s}\n")
        print(f"{len(rows)} kernel names -> {out}")
        return 0

    rows = read_manifest(args.manifest)
    names = [n for n, _ in rows]
    if args.check_dispatchers:
        return check_dispatchers(args.addon, args.manifest)
    if not rows:
        print(f"FAIL: empty manifest {args.manifest}")
        return 1
    if len(set(rows)) != len(rows):
        dupes = sorted({r for r in rows if rows.count(r) > 1})
        print(f"FAIL: duplicate lines in the manifest: {dupes[:5]}")
        return 1
    if [(n.encode(), s.encode()) for n, s in rows] != sorted((n.encode(), s.encode()) for n, s in rows):
        print("FAIL: the manifest is not sorted by name (byte order); addon_kernel_id() binary-searches it")
        return 1
    bad = [n for n in names if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n)]
    if bad:
        print(f"FAIL: not C identifiers: {bad[:5]}")
        return 1
    missing_src = sorted({s for _, s in rows if not os.path.exists(os.path.join(os.path.dirname(args.manifest), s + ".hip"))})
    if missing_src:
        print(f"FAIL: manifest code objects with no kernels/<stem>.hip: {missing_src[:5]}")
        return 1
    ids = [kernel_id(n) for n in sorted(set(names))]
    if len(set(ids)) != len(ids):
        print("FAIL: id collision (change the salt)")
        return 1
    keys = [name_key(n) for n in sorted(set(names))]
    if len(set(keys)) != len(keys):
        print("FAIL: name key collision")
        return 1

    salt_fingerprint = hashlib.sha256(SALT.encode()).hexdigest()[:12]
    outputs = {args.header: render_header(rows, salt_fingerprint), args.aliases: render_aliases(rows, salt_fingerprint)}

    if args.check:
        for path, text in outputs.items():
            try:
                current = open(path).read()
            except OSError as exc:
                print(f"FAIL: {exc}")
                return 1
            if current != text:
                print(f"FAIL: {path} is stale - run tools/gen-kernel-ids.py")
                return 1
        # engine#112-review / gpu-kernels#111: two tools report a manifest size and they differ by one, which has now
        # cost two separate investigations (both mine). The manifest holds one line per (kernel, object) pair, so a
        # kernel that lives in two objects -- fa_decode_d128_v2u8 in fa_decode and fa_decode_q8 -- is two entries and
        # one name. Say that here rather than making the next reader count it.
        print(f"headers match the manifest ({len(rows)} kernel-object entries)")
    else:
        for path, text in outputs.items():
            with open(path, "w") as f:
                f.write(text)
        print(f"{len(rows)} kernel ids -> {args.header}, {args.aliases} (salt fingerprint {salt_fingerprint})")

    if args.map:
        os.makedirs(os.path.dirname(os.path.abspath(args.map)), exist_ok=True)
        with open(args.map, "w") as f:
            f.write(f"# gpu-kernels kernel id map, build {salt_fingerprint}\n")
            f.write("# name\tid\tcode object\n")
            for n, s in rows:
                f.write(f"{n}\t{kernel_id(n)}\t{s}\n")
        print(f"map -> {args.map}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
