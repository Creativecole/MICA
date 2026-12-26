"""Stage rotation and uniform workgroup barriers for tiled GEMM."""


def emit_pipeline(b, cfg, wave_v, k_off, k_left, issue_global_loads, write_lds_stage, compute_stage):
    row_bytes = cfg.row_bytes
    if cfg.double_buffer:
        # Prime stage 0.
        ab, bb = issue_global_loads(k_off, "p0")
        b.wait(*ab, *bb)
        write_lds_stage(0, ab, bb)
        b.wait_queue("lgkmcnt", 0)
        b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])

        if cfg.pingpong:
            # Stagger upper 4 waves (waves 4..7) one barrier phase behind waves 0..3 so
            # the two wave halves alternate MFMA (prio 1) against VMEM issue and disjoint
            # LDS writes across the 3-slot loop without adding internal loop branches.
            with b.lanes(wave_v >= 4, skip_if_empty=True):
                b.barrier()

        # Check whether k_tiles == 1 (jump straight to drain).
        b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_v5_drain0"])

        loop_lbl = b.label(".L_v5_loop")
        if cfg.pingpong:
            # Slot A: global prefetch (prio 0) -> barrier -> Slot B: MFMA stage 0 (prio 1)
            # -> barrier -> Slot C: wait VMEM + write stage 1 + lgkmcnt(0) -> barrier.
            ab_n, bb_n = issue_global_loads(k_off, "nx")
            b.barrier()
            compute_stage(0, "c0")
            b.barrier()
            b.wait(*ab_n, *bb_n)
            write_lds_stage(1, ab_n, bb_n)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
        else:
            # Stage 0 and 1 are disjoint; the prior post-write barrier already retired all
            # readers of stage 1 before entering this step.
            ab_n, bb_n = issue_global_loads(k_off, "nx")
            compute_stage(0, "c0")
            b.wait(*ab_n, *bb_n)
            write_lds_stage(1, ab_n, bb_n)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
        b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
        b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
        b.emit("s_cbranch_scc1", srcs=[".L_v5_drain1"])

        if cfg.pingpong:
            ab_p, bb_p = issue_global_loads(k_off, "pv")
            b.barrier()
            compute_stage(1, "c1")
            b.barrier()
            b.wait(*ab_p, *bb_p)
            write_lds_stage(0, ab_p, bb_p)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
        else:
            ab_p, bb_p = issue_global_loads(k_off, "pv")
            compute_stage(1, "c1")
            b.wait(*ab_p, *bb_p)
            write_lds_stage(0, ab_p, bb_p)
            b.wait_queue("lgkmcnt", 0)
            b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
        b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
        b.emit("s_cmp_eq_u32", srcs=[k_left, 0])
        b.emit("s_cbranch_scc0", srcs=[loop_lbl])

        b.label(".L_v5_drain0")
        if cfg.pingpong:
            # Un-stagger waves 0..3 so waves 4..7 finish writing stage 0 before drain compute.
            with b.lanes(wave_v < 4, skip_if_empty=True):
                b.barrier()
        compute_stage(0, "d0", drain=True)
        b.emit("s_branch", srcs=[".L_v5_epi"])

        b.label(".L_v5_drain1")
        if cfg.pingpong:
            # Un-stagger waves 0..3 so waves 4..7 finish writing stage 1 before drain compute.
            with b.lanes(wave_v < 4, skip_if_empty=True):
                b.barrier()
        compute_stage(1, "d1", drain=True)
        b.label(".L_v5_epi")
    else:
        loop_lbl = b.label(".L_v5_sb")
        ab, bb = issue_global_loads(k_off, "sb")
        b.wait(*ab, *bb)
        write_lds_stage(0, ab, bb)
        b.wait_queue("lgkmcnt", 0)
        b.barrier()
        compute_stage(0, "csb")
        b.barrier()
        b.emit("s_add_u32", dsts=[k_off], srcs=[k_off, row_bytes])
        b.emit("s_sub_u32", dsts=[k_left], srcs=[k_left, 1])
        b.emit("s_cbranch_scc0", srcs=[loop_lbl])
