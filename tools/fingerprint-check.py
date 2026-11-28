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

"""fingerprint-check: verifies the build metadata constants and the opaque kernel names of this tree in built
artifacts.

Build metadata is a 16-byte constant emitted into .rodata of every shipped artifact so a build can be told
apart later (kernels/hrx_build_metadata.h for each HIP code object, hrx-build-metadata.h for the add-on
library). Per artifact this tool checks that the expected bytes are present exactly once, and it fails if the
value could ever be printed by `strings` (as raw bytes or as its hex text).

  tools/fingerprint-check.py <artifact>...      # .hsaco / .so / .o; a directory is scanned recursively

Per code object it also checks the kernel names: the AMDGPU metadata and the symbol table must carry only the
opaque ids from kernels/hrx_kernel_ids.h, no readable kernel name from kernels/hrx_kernel_names.txt may appear,
and each code object's id set must equal the manifest rows for its stem (a kernel compiled under a stale id, a
manifest entry with no kernel, or a kernel moved to another file without its manifest line fails here).

Exit 0 when every artifact is clean, 1 when one is missing the value, holds more than one copy, carries it as
text, or exposes a readable kernel name. tools/check.sh builds the artifacts and runs this.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
IDS_HEADER = os.path.join(HERE, "..", "addons", "hip-hrx", "kernels", "hrx_kernel_ids.h")
NAME_MANIFEST = os.path.join(HERE, "..", "addons", "hip-hrx", "kernels", "hrx_kernel_names.txt")

# Component -> (16-byte value, artifact suffixes). Keep in sync with addons/hip-hrx/hrx-build-metadata.h and
# addons/hip-hrx/kernels/hrx_build_metadata.h.
METADATA = {
    "kernels": (
        bytes([0x68, 0x06, 0x40, 0xC2, 0x56, 0x52, 0x98, 0xC3, 0x63, 0xE8, 0x16, 0x52, 0x27, 0x50, 0x1B, 0x42]),
        (".hsaco",),
    ),
    "library": (
        bytes([0xF0, 0x21, 0xCC, 0x1C, 0xCB, 0x06, 0x57, 0xC9, 0x25, 0x48, 0xC2, 0x2C, 0x92, 0xA5, 0xF4, 0xC8]),
        (".o", ".so"),
    ),
}


def printable_run(value: bytes) -> bool:
    """True when `strings` (runs of >= 4 printable bytes) would show part of the value."""
    run = 0
    for b in value:
        run = run + 1 if 0x20 <= b <= 0x7E else 0
        if run >= 4:
            return True
    return False


def text_forms(value: bytes):
    """The ways the value could be written as text."""
    return (value.hex().encode(), value.hex().upper().encode())


def component_for(path: str):
    for name, (value, suffixes) in METADATA.items():
        if path.endswith(suffixes):
            return name, value
    return None, None


def collect(argv):
    out = []
    for arg in argv:
        if os.path.isdir(arg):
            for root, _dirs, files in os.walk(arg):
                out.extend(os.path.join(root, f) for f in sorted(files) if f.endswith((".hsaco", ".o", ".so")))
        elif os.path.isfile(arg):
            out.append(arg)
        else:
            print(f"FAIL: no such artifact {arg}")
    return out


OPAQUE_ID = re.compile(r"^k_[0-9a-f]{12}$")


def load_kernel_ids(path=IDS_HEADER):
    """name -> id from the generated header (the same table the kernels are compiled with)."""
    ids = {}
    with open(path) as f:
        for line in f:
            m = re.match(r"#define HRX_ID_(\S+) (k_[0-9a-f]{12})$", line.strip())
            if m:
                ids[m.group(1)] = m.group(2)
    return ids


def load_kernel_rows(path=NAME_MANIFEST):
    """[(name, code object stem)] from the manifest (tools/gen-kernel-ids.py owns the format)."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                parts = line.split()
                rows.append((parts[0], parts[1] if len(parts) > 1 else None))
    return rows


def metadata_symbols(data: bytes):
    """The kernel names and symbols in the amdhsa metadata (msgpack: ".name"/".symbol" + a fixstr/str8 value)."""
    out = []
    for key in (b"\xa5.name", b"\xa7.symbol"):
        for m in re.finditer(re.escape(key), data):
            p = m.end()
            b = data[p]
            if 0xA0 <= b <= 0xBF:
                n, p = b & 0x1F, p + 1
            elif b == 0xD9:
                n, p = data[p + 1], p + 2
            else:
                continue
            out.append(data[p:p + n].decode("latin-1"))
    return out


def check_kernel_names(files, ids):
    """Every code object must expose only opaque ids - exactly the ones the manifest assigns to it - and no
    readable kernel name may appear anywhere in it (metadata, symbol table, any section)."""
    rows = load_kernel_rows() if os.path.exists(NAME_MANIFEST) else []
    names = sorted({n for n, _ in rows}, key=len, reverse=True)
    failures = 0
    hsacos = [f for f in files if f.endswith(".hsaco")]
    seen_ids = set()
    stems_seen = set()
    for path in hsacos:
        stem = os.path.basename(path).split(".")[0]
        stems_seen.add(stem)
        with open(path, "rb") as f:
            data = f.read()
        for name in names:
            if name.encode() in data:
                print(f"FAIL {path}: readable kernel name {name!r} is still in the object")
                failures += 1
        here = set()
        for sym in metadata_symbols(data):
            base = sym[:-3] if sym.endswith(".kd") else sym
            if not OPAQUE_ID.match(base):
                print(f"FAIL {path}: metadata carries the readable symbol {sym!r}")
                failures += 1
            else:
                here.add(base)
        seen_ids |= here
        if rows:
            want = {ids[n] for n, s in rows if s == stem}
            if here != want:
                print(f"FAIL {path}: ids {len(here)} vs manifest {len(want)} for {stem}: "
                      f"missing {sorted(want - here)[:3]}, not in the manifest {sorted(here - want)[:3]}")
                failures += 1
    if rows:
        unbuilt = sorted({s for _, s in rows} - stems_seen)
        if unbuilt:
            print(f"FAIL: manifest code objects not among the checked artifacts: {unbuilt[:5]}")
            failures += 1
        if failures == 0:
            print(f"ok   kernels  {len(hsacos)} code objects expose {len(seen_ids)} opaque ids "
                  f"({len(rows)} manifest rows), each object exactly its manifest ids, no readable kernel name")
    return failures


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0

    failures = 0
    for name, (value, _suffixes) in METADATA.items():
        if printable_run(value):
            print(f"FAIL {name}: the value has a printable run, `strings` would show it")
            failures += 1

    files = collect(argv)
    if not files:
        print("FAIL: no artifacts to check (build the code objects and the add-on library first)")
        return 1

    objects = []  # add-on library objects: exactly one of them defines the constant
    checked = 0
    for path in files:
        name, value = component_for(path)
        if name is None:
            print(f"FAIL {path}: not a code object, object or library")
            failures += 1
            continue
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError as exc:
            print(f"FAIL {path}: {exc}")
            failures += 1
            continue
        checked += 1
        if path.endswith(".o"):
            objects.append((path, name, data))
            continue
        count = data.count(value)
        want = 1
        ok = count == want
        print(f"{'ok  ' if ok else 'FAIL'} {name:7s} {path}  {count} occurrence(s), want {want}")
        failures += 0 if ok else 1
        for form in text_forms(value):
            if form in data:
                print(f"FAIL {path}: the value appears as text")
                failures += 1

    if objects:
        for name in METADATA:
            mine = [(p, d) for p, n, d in objects if n == name]
            if not mine:
                continue
            total = sum(d.count(METADATA[name][0]) for _p, d in mine)
            ok = total == 1
            print(f"{'ok  ' if ok else 'FAIL'} {name:7s} {len(mine)} add-on object(s)  {total} occurrence(s), want 1")
            failures += 0 if ok else 1
            for path, data in mine:
                for form in text_forms(METADATA[name][0]):
                    if form in data:
                        print(f"FAIL {path}: the value appears as text")
                        failures += 1

    if any(f.endswith(".hsaco") for f in files):
        failures += check_kernel_names(files, load_kernel_ids())

    print(f"{checked} artifact(s) checked, {failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
