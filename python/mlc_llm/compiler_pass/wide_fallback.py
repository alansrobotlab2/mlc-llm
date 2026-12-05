"""dlight Fallback for elementwise kernels, with more than one element per thread."""

from typing import Optional

from tvm import s_tir, tirx
from tvm.s_tir import dlight as dl
from tvm.s_tir.dlight import base
from tvm.s_tir.dlight.analysis import normalize_prim_func
from tvm.s_tir.dlight.base import try_inline
from tvm.target import Target


class WideFallback(dl.gpu.Fallback):
    """`dl.gpu.Fallback`, except that a large pure-elementwise block is split
    `[blocks, threads, vec]`: each thread walks `vec` consecutive elements.

    Stock Fallback maps one output element to one thread, 1024 threads per CTA. For an fp16
    elementwise kernel over a prefill chunk that is 2 bytes of work per thread, and the kernel
    is bound by CTA turnover at 12-14 G elements/s (a 512-token add of two 4-stream tensors:
    315 us for 22 MB, 71 GB/s on a 156 GB/s device). See scripts/ewise_sched_bench.py.

    Blocks whose fused spatial extent is a constant below `min_static_elems` (every decode
    kernel) and blocks with reduction loops are scheduled exactly as stock, so their generated
    code does not change.
    """

    def __init__(
        self, threads: int = 256, vec: int = 8, min_static_elems: int = 1 << 18, interleave: bool = True
    ):
        self.threads = threads
        self.vec = vec
        self.min_static_elems = min_static_elems
        # interleave: a thread's `vec` elements are `threads` apart, so each of its loads is
        # contiguous with its warp neighbours'; otherwise they are consecutive
        self.interleave = interleave

    def apply(  # pylint: disable=too-many-locals
        self, func: tirx.PrimFunc, target: Target, _: bool
    ) -> Optional[s_tir.Schedule]:
        if not isinstance(func, tirx.PrimFunc) or not self.is_target_available(target):
            return None
        max_threads_per_block = base.max_threads_per_block(target)

        sch = s_tir.Schedule(func)
        block_infos = normalize_prim_func(sch)
        if block_infos is None:
            return None

        block_infos = try_inline(sch, block_infos)
        reduction_blocks = []
        for block in block_infos:
            s_loops, r_loops, o_loops = [], [], []
            dom_kind = block.dom_kind()
            block = block.block_rv
            loops = sch.get_loops(block)
            if any(sch.get(l).thread_binding is not None for l in loops) or len(loops) == 0:
                continue
            for loop, iter_type in zip(loops, dom_kind):
                {"S": s_loops, "R": r_loops, "O": o_loops}[iter_type].append(loop)
            if not s_loops:
                s_loops.append(sch.add_unit_loop(block))
            sch.reorder(*s_loops, *r_loops, *o_loops)
            fused = sch.fuse(*s_loops)
            extent = sch.get(fused).extent
            small = isinstance(extent, tirx.IntImm) and int(extent) < self.min_static_elems
            if r_loops or o_loops or small or self.vec <= 1 and self.threads == max_threads_per_block:
                bx, tx = sch.split(fused, factors=[None, max_threads_per_block])
            elif self.interleave:
                bx, vx, tx = sch.split(fused, factors=[None, self.vec, self.threads])
                sch.reorder(bx, tx, vx)
            else:
                bx, tx, _ = sch.split(fused, factors=[None, self.threads, self.vec])
            sch.bind(bx, "blockIdx.x")
            sch.bind(tx, "threadIdx.x")
            if len(r_loops) > 0:
                reduction_blocks.append((block, r_loops[0]))

        for block, r_loop in reduction_blocks:
            sch.decompose_reduction(block, r_loop)
        return sch
