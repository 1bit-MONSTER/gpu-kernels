#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong. All rights reserved.
# Proprietary and confidential. Distributed only as compiled binaries under the
# 1bit Binary License (LICENSE-BINARY).

"""fingerprint-check: verifies the build metadata constants of this tree in built artifacts.

Build metadata is a 16-byte constant emitted into .rodata of every shipped artifact so a build can be told
apart later (kernels/hrx_build_metadata.h for each HIP code object, hrx-build-metadata.h for the add-on
library). Per artifact this tool checks that the expected bytes are present exactly once, and it fails if the
value could ever be printed by `strings` (as raw bytes or as its hex text).

  tools/fingerprint-check.py <artifact>...      # .hsaco / .so / .o; a directory is scanned recursively

Exit 0 when every artifact is clean, 1 when one is missing the value, holds more than one copy, or carries it
as text. tools/check.sh builds the artifacts and runs this.
"""

import os
import sys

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

    print(f"{checked} artifact(s) checked, {failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
