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
"""Every kernel in a built code object must have a registry entry -- per object.

A `.hsaco` carries each entry point as a `.kd` symbol whose name is the kernel's build id,
`k_<12 hex of sha256(SALT:name)>` (tools/gen-kernel-ids.py). The registry header is generated
from `kernels/hrx_kernel_names.txt`, and the host side can only dispatch a kernel it has an id
for: an object can therefore contain a kernel that no matcher can ever select, and
hip-abi-check then reports "the code object has no kernel of that name" about a kernel the
object demonstrably contains.

Measured 2026-11-15 against a gfx1151 build tree: 454 distinct ids in 63 objects, 442 in the
header, and **all 12 object ids with no header entry in one object** (hrx_dense_prefill) -- which
is why the check is per object: a fleet-wide total hides which kernel family is wrong, and three separate fixes
were made by hand before anyone compared the sets at all.

The ids are one-way: `strings <object> | grep hrx_dp_` finds nothing (fingerprint-check.py:17),
so this reports THAT kernels are unreachable and which object holds them, never which names.

This is a reader. `gen-kernel-ids.py --objects` is a *writer* that rewrites the generated header;
using it as a check dropped all 11 q4_1 entries the one time it was run that way.

It also checks the other direction (gpu-kernels#95 review): a header entry that no object carries
is a kernel the registry promises and the build no longer emits -- an object that silently stopped
being built leaves every remaining object clean, so the per-object check alone reports green after
the object is deleted. The baseline is 0 only when the header and the objects come from the SAME
gpu-kernels revision: a build directory compiled from an older add-on checkout, read against this
checkout's header, reports every kernel added since as "in no object" (#98 review: a tree 46 commits
behind main reported 49). For a build directory, pass --header <its GGML_HRX_HIP_ADDON_DIR>/kernels/
hrx_kernel_ids.h. Measured at 2621f88 with matching header: 59 objects (tools/check.sh output) and
63 objects (a llama.cpp build's hip-code-objects) both report 0 of 465. Pass --partial when DIR
deliberately holds only some objects.

Usage:
  tools/check-kernel-ids.py --objects DIR [--objects DIR ...] [--header PATH] [--partial] [--quiet]
Exit 0 when every object's ids are in the header and (without --partial) every header entry is in
some object, 1 otherwise.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_HEADER = os.path.join(HERE, "..", "addons", "hip-hrx", "kernels", "hrx_kernel_ids.h")
ID_RE = re.compile(r"k_[0-9a-f]{12}")
KOBJECT_SUFFIXES = (".hsaco", ".o")


def objdump_tool():
    """First working llvm-objdump, preferring an unversioned one."""
    for name in ("llvm-objdump", "llvm-objdump-19", "llvm-objdump-20", "llvm-objdump-18"):
        path = shutil.which(name)
        if path:
            return path
    return None


def header_ids(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return set(ID_RE.findall(handle.read()))


def object_ids(tool, path):
    """The `.kd` entry points of one object. Returns (ids, error)."""
    result = subprocess.run(
        [tool, "--syms", path], capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0:
        return set(), (result.stderr or "").strip().splitlines()[:1]
    ids = set()
    for line in result.stdout.splitlines():
        if ".kd" not in line:
            continue
        match = ID_RE.search(line)
        if match:
            ids.add(match.group(0))
    return ids, None


def compare(per_object, known, partial=False):
    """Pure half of the check: which objects hold ids the registry does not define.

    Split out so the verdict logic can be self-tested without a build (see --self-test). An
    object with no `.kd` symbols at all is *skipped*, not failed: the in-tree kernels
    (hip_top_k_f32, q41_decode, hip_smoke, ...) are not built through the id scheme, so requiring
    an id from them would fail every real tree -- the first version of this rule did exactly that
    and the run against a gfx1151 build caught it. "Nothing was checked" is caught once, by the
    caller, when no object in the set carries an id at all.
    """
    problems = []
    for name, ids in per_object:
        if not ids:
            continue
        missing = ids - known
        if missing:
            problems.append((name, "%d of %d kernels have no registry entry" % (len(missing), len(ids)),
                             sorted(missing)))
    if not partial:
        emitted = set().union(*(ids for _, ids in per_object)) if per_object else set()
        unbuilt = known - emitted
        if unbuilt:
            problems.append(("registry", "%d of %d entries are in no object" % (len(unbuilt), len(known)),
                             sorted(unbuilt)))
    return problems


SELFTEST_CASES = [
    # (known, per-object, expect_rc, expect_in_output)
    ({"k_aaaaaaaaaaaa"}, [("a.hsaco", {"k_aaaaaaaaaaaa"})], 0, None),
    ({"k_aaaaaaaaaaaa"}, [("a.hsaco", {"k_aaaaaaaaaaaa", "k_bbbbbbbbbbbb"})], 1, "a.hsaco"),
    (set(), [("core.hsaco", set())], 2, None),   # no ids anywhere -> not "clean"
    (set(), [], 2, None),
    # a registry entry no object carries: an object that stopped being built (the #95 review mutation)
    ({"k_aaaaaaaaaaaa", "k_bbbbbbbbbbbb"}, [("a.hsaco", {"k_aaaaaaaaaaaa"})], 1, "in no object"),
]


def self_test():
    """Exercise the arms that must not need a GPU, a build, or llvm-objdump.

    The third case is the one that keeps this honest: an object with no ids is a broken build or a
    broken symbol filter, and it must not read as "clean". That is the failure mode this fleet
    has hit four times in one night under different names (a skipped job, a 0 s row, a phase that
    never ran, a skip ctest cannot see).
    """
    failures = 0
    for known, per_object, expect_rc, needle in SELFTEST_CASES:
        problems = compare(per_object, known)
        rendered = " ".join("%s: %s" % (name, why) for name, why, _ in problems)
        # same order as main(): nothing to inspect is rc 2, before any per-object verdict
        if not any(ids for _, ids in per_object):
            rc = 2
        else:
            rc = 1 if problems else 0
        ok = rc == expect_rc and (needle is None or needle in rendered)
        print(("ok   " if ok else "FAIL ") + "expect rc %d, got %d%s"
              % (expect_rc, rc, "" if ok else " :: " + rendered))
        failures += not ok
    print("self-test: %d case(s), %d failure(s)" % (len(SELFTEST_CASES), failures))
    return 1 if failures else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--objects", action="append", default=[], metavar="DIR")
    parser.add_argument("--header", default=DEFAULT_HEADER)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--partial", action="store_true",
                        help="DIR holds only some objects: skip the header-entry-in-no-object direction")
    parser.add_argument("--self-test", action="store_true",
                        help="exercise the verdict logic on fixtures; needs no build or objdump")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()
    if not args.objects:
        parser.error("at least one --objects DIR is required")
    tool = objdump_tool()
    if tool is None:
        print("check-kernel-ids: no llvm-objdump on PATH", file=sys.stderr)
        return 2
    if not os.path.isfile(args.header):
        print("check-kernel-ids: no registry header at %s" % args.header, file=sys.stderr)
        return 2

    known = header_ids(args.header)
    files = []
    for directory in args.objects:
        for suffix in KOBJECT_SUFFIXES:
            files.extend(sorted(glob.glob(os.path.join(directory, "**", "*" + suffix), recursive=True)))

    # A build tree that yields no objects must fail: "nothing to check" and "all clean" are not
    # the same verdict, and the silent version of that mistake is how a guard stops guarding.
    if not files:
        print("check-kernel-ids: no %s under %s" % ("/".join(KOBJECT_SUFFIXES), ", ".join(args.objects)),
              file=sys.stderr)
        return 2

    per_object = []
    total = 0
    for path in files:
        ids, error = object_ids(tool, path)
        if error:
            print("check-kernel-ids: %s: %s" % (os.path.basename(path), error[0]), file=sys.stderr)
            return 2
        total += len(ids)
        per_object.append((os.path.basename(path), ids))

    # "Nothing was checked" is a different verdict from "all clean", and this is the one place the
    # difference can be seen: if no object in the set carries a kernel id, the id scheme or the
    # symbol filter produced nothing and a pass would be a claim about no data at all.
    if not any(ids for _, ids in per_object):
        print("check-kernel-ids: no object under %s carries a kernel id: the symbol filter or the id "
              "scheme produced nothing, which is not the same verdict as a clean tree"
              % ", ".join(args.objects), file=sys.stderr)
        return 2

    problems = compare(per_object, known, partial=args.partial)
    for name, why, missing in problems:
        print("check-kernel-ids: %s: %s (%s)" % (name, why, " ".join(missing)), file=sys.stderr)
    failures = len(problems)

    if failures:
        print(
            "check-kernel-ids: %d problem(s).\n"
            "  An object with kernels the registry cannot dispatch:\n"
            "  add the missing kernel names to kernels/hrx_kernel_names.txt and re-run\n"
            "  tools/gen-kernel-ids.py (do NOT hand-edit hrx_kernel_ids.h: a hand-merged id\n"
            "  compiles and disagrees with the object for exactly one kernel).\n"
            "  Ids are one-way, so the names must come from the source side.\n"
            "  'registry: N entries are in no object': the header is newer than the objects (pass the build's\n"
            "  own --header <addon>/kernels/hrx_kernel_ids.h), an object the header expects was not built\n"
            "  (compare the code-object list with the build log), or DIR holds a subset (--partial)." % failures,
            file=sys.stderr,
        )
        return 1
    if not args.quiet:
        print("check-kernel-ids: %d objects, %d kernel ids, %d registry entries, all dispatched%s"
              % (len(files), total, len(known), " (partial: entries in no object not checked)" if args.partial else ", 0 in no object"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
