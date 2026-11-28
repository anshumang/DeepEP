#!/usr/bin/env python3
"""Simplicity metrics of the unordered hybrid dispatch + combine at a git revision.
usage: simplicity.py REV [REV ...]   (run inside the DeepEP repo)"""
import re, subprocess, sys

DEVICE = [r"deep_ep/include/deep_ep/impls/hybrid_dispatch_unordered.*\.cuh",
          r"deep_ep/include/deep_ep/impls/hybrid_combine_unordered.*\.cuh",
          r"deep_ep/include/deep_ep/impls/dispatch_copy_epilogue.*\.cuh"]
HOST = [r"csrc/kernels/elastic/(dispatch|combine|kernel_select|dispatch_unordered|combine_unordered)\.hpp",
        r"csrc/kernels/backend/gin_unordered\.hpp",
        r"deep_ep/include/deep_ep/common/(gin_resource_alloc|gin_resource_alloc_unordered|qp_mapping|qp_mapping_unordered)\.cuh"]


def files(rev, pats):
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", rev], capture_output=True, text=True).stdout.split()
    return [n for n in names if any(re.fullmatch(p, n) for p in pats)]


def code(rev, path):
    src = subprocess.run(["git", "show", "%s:%s" % (rev, path)], capture_output=True, text=True).stdout
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return [l for l in src.splitlines() if l.strip() and not l.strip().startswith("//")]


def impl_template_params(lines, fn):
    """Template parameters of the kernel `fn`: (free, defaulted)."""
    text = "\n".join(lines)
    i = text.find(fn + "(")
    if i < 0:
        return (0, 0)
    head = text[text.rfind("template", 0, i):text.rfind("__global__", 0, i)]
    params = re.findall(r"\b(?:bool|int|int64_t|uint32_t|typename|class)\s+(k\w+)\s*(=)?", head)
    return (sum(1 for _, d in params if not d), sum(1 for _, d in params if d))


def metrics(rev):
    dev = {f: code(rev, f) for f in files(rev, DEVICE)}
    host = {f: code(rev, f) for f in files(rev, HOST)}
    kern = [l for f, ls in dev.items() if "epilogue" not in f and "legacy" not in f for l in ls]
    alld = [l for ls in dev.values() for l in ls]
    tps = [impl_template_params(ls, fn) for f, ls in dev.items() if "legacy" not in f
           for fn in ("hybrid_unordered_dispatch_impl", "hybrid_unordered_combine_impl") if fn.split("_")[2] in f]
    tp = "%d free + %d defaulted" % (sum(a for a, _ in tps), sum(b for _, b in tps))
    roles = sum(1 for l in kern if re.match(r"\s*(\}\s*else\s+)?if\s*\(\s*(warp_idx|lane_idx)\s*<", l)) + 2
    sync = dict(
        named_barriers=sum(len(re.findall(r"sync_warp_group|sync_aligned|bar\.sync|__syncthreads|grid_sync", l)) for l in kern),
        mbarrier_waits=sum(len(re.findall(r"mbarrier_wait", l)) for l in kern),
        spin_loops=sum(len(re.findall(r"timeout_while|while\s*\(\s*(true|1)\s*\)|while\s*\(\s*ptx::ld_acquire", l)) for l in kern))
    branches = sum(len(re.findall(r"if\s+constexpr|^\s*#\s*if", l)) for l in kern)
    return dict(rev=rev, device_files=len(dev), device_ncloc=len(alld), kernel_ncloc=len(kern),
                host_ncloc=sum(len(v) for v in host.values()), template_params=tp, role_branches=roles,
                constexpr_or_if=branches, **sync)


rows = [metrics(r) for r in sys.argv[1:]]
keys = list(rows[0])
print("| " + " | ".join(keys) + " |")
print("|" + "---|" * len(keys))
for r in rows:
    print("| " + " | ".join(str(r[k]) for k in keys) + " |")
