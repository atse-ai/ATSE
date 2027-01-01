//! Raw function table for `atse_cuda.h` (ABI v2), resolved with libloading.

use std::ffi::{c_char, c_void};
use std::path::Path;

pub const ABI_VERSION: u32 = 11;

/// `atse_cuda_ecsq_il_part` (ABI v10).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RawEcsqPart {
    pub streams: u64,
    pub offsets: u64,
    pub tbl: u64,
    pub aux: u64,
    pub y: u64,
    pub rows: i32,
    pub row_block: i32,
}

#[repr(C)]
pub struct RawDeviceInfo {
    pub name: [c_char; 256],
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_mem_bytes: u64,
    pub free_mem_bytes: u64,
    pub multiprocessors: i32,
    pub pci_bus_id: i32,
    pub pci_device_id: i32,
    pub reserved: i32,
}

impl Default for RawDeviceInfo {
    fn default() -> Self {
        RawDeviceInfo {
            name: [0; 256],
            cc_major: 0,
            cc_minor: 0,
            total_mem_bytes: 0,
            free_mem_bytes: 0,
            multiprocessors: 0,
            pci_bus_id: 0,
            pci_device_id: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub in_use_bytes: u64,
    pub cached_bytes: u64,
    pub peak_in_use_bytes: u64,
    pub device_allocs: u64,
    pub pool_hits: u64,
    pub arena_bytes: u64,
    pub arena_used_bytes: u64,
}

type Ctx = *mut c_void;

macro_rules! api {
    ($($field:ident : $sym:literal => fn($($arg:ty),*) $(-> $ret:ty)?;)*
     @optional { $($ofield:ident : $osym:literal => fn($($oarg:ty),*) $(-> $oret:ty)?;)* }) => {
        pub struct Api {
            _lib: libloading::Library,
            $(pub $field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            // Additive symbols newer than some built DLLs: None when the library predates them.
            $(pub $ofield: Option<unsafe extern "C" fn($($oarg),*) $(-> $oret)?>,)*
        }

        impl Api {
            pub fn load(path: &Path) -> Result<Api, libloading::Error> {
                let lib = open(path)?;
                // SAFETY: each symbol is declared in atse_cuda.h with exactly
                // this C signature; the ABI version is checked by the caller
                // before any other function is used.
                unsafe {
                    $(let $field = *lib.get::<unsafe extern "C" fn($($arg),*) $(-> $ret)?>(concat!($sym, "\0").as_bytes())?;)*
                    $(let $ofield = lib
                        .get::<unsafe extern "C" fn($($oarg),*) $(-> $oret)?>(concat!($osym, "\0").as_bytes())
                        .ok()
                        .map(|f| *f);)*
                    Ok(Api { _lib: lib, $($field,)* $($ofield,)* })
                }
            }
        }
    };
}

api! {
    abi_version: "atse_cuda_abi_version" => fn() -> u32;
    last_error: "atse_cuda_last_error" => fn() -> *const c_char;
    versions: "atse_cuda_versions" => fn(*mut i32, *mut i32) -> i32;
    device_count: "atse_cuda_device_count" => fn(*mut i32) -> i32;
    device_info: "atse_cuda_device_info_get" => fn(i32, *mut RawDeviceInfo) -> i32;
    ctx_create: "atse_cuda_ctx_create" => fn(i32, *mut Ctx) -> i32;
    ctx_destroy: "atse_cuda_ctx_destroy" => fn(Ctx);
    synchronize: "atse_cuda_synchronize" => fn(Ctx) -> i32;
    malloc: "atse_cuda_malloc" => fn(Ctx, u64, *mut u64) -> i32;
    free: "atse_cuda_free" => fn(Ctx, u64) -> i32;
    pool_trim: "atse_cuda_pool_trim" => fn(Ctx) -> i32;
    pool_reserve: "atse_cuda_pool_reserve" => fn(Ctx, u64) -> i32;
    pool_stats: "atse_cuda_pool_stats_get" => fn(Ctx, *mut PoolStats) -> i32;
    mem_info: "atse_cuda_mem_info" => fn(Ctx, *mut u64, *mut u64) -> i32;
    host_alloc_pinned: "atse_cuda_host_alloc_pinned" => fn(u64, *mut *mut c_void) -> i32;
    host_free_pinned: "atse_cuda_host_free_pinned" => fn(*mut c_void) -> i32;
    memcpy_h2d: "atse_cuda_memcpy_h2d" => fn(Ctx, u64, *const c_void, u64) -> i32;
    memcpy_d2h: "atse_cuda_memcpy_d2h" => fn(Ctx, *mut c_void, u64, u64) -> i32;
    memcpy_d2d: "atse_cuda_memcpy_d2d" => fn(Ctx, u64, u64, u64) -> i32;
    memset: "atse_cuda_memset" => fn(Ctx, u64, i32, u64) -> i32;
    memcpy2d_d2d: "atse_cuda_memcpy2d_d2d" => fn(Ctx, u64, u64, u64, u64, u64, u64) -> i32;
    event_record: "atse_cuda_event_record" => fn(Ctx, *mut u64) -> i32;
    event_elapsed: "atse_cuda_event_elapsed_ms" => fn(Ctx, u64, u64, *mut f32) -> i32;
    gemm_bf16: "atse_cuda_gemm_bf16" => fn(Ctx, u64, u64, u64, i32, i32, i32, f32) -> i32;
    gemm_bf16_ldc: "atse_cuda_gemm_bf16_ldc" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, f32) -> i32;
    gemv_bf16: "atse_cuda_gemv_bf16" => fn(Ctx, u64, u64, u64, i32, i32, i32) -> i32;
    f32_to_bf16: "atse_cuda_f32_to_bf16" => fn(Ctx, u64, u64, u64) -> i32;
    bf16_to_f32: "atse_cuda_bf16_to_f32" => fn(Ctx, u64, u64, u64) -> i32;
    rmsnorm: "atse_cuda_rmsnorm" => fn(Ctx, u64, u64, u64, i32, i32, f32, i32) -> i32;
    rope: "atse_cuda_rope" => fn(Ctx, u64, u64, i32, i32, i32, f32) -> i32;
    kv_store: "atse_cuda_kv_store" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
    attention: "atse_cuda_attention" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
    vq_dequant_bf16: "atse_cuda_vq_dequant_bf16" => fn(Ctx, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32) -> i32;
    vq_gemv: "atse_cuda_vq_gemv" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
    nra_dequant_bf16: "atse_cuda_nra_dequant_bf16" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
    nra_gemv: "atse_cuda_nra_gemv" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
    nra_gemv_xc: "atse_cuda_nra_gemv_xc" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
    ecsq_decode_i8: "atse_cuda_ecsq_decode_i8" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32;
    ecsq_il_decode_i8: "atse_cuda_ecsq_il_decode_i8" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32;
    ecsq_gemv_i8: "atse_cuda_ecsq_gemv_i8" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
    ecsq_i8_to_bf16: "atse_cuda_ecsq_i8_to_bf16" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
    ecsq_il_decode_i8_fast: "atse_cuda_ecsq_il_decode_i8_fast" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32;
    ecsq_il_gemv: "atse_cuda_ecsq_il_gemv" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32;
    ecsq_il_gemv_group: "atse_cuda_ecsq_il_gemv_group" => fn(Ctx, *const RawEcsqPart, i32, u64, i32, i32, u64) -> i32;
    ecsq_il_decode_bf16: "atse_cuda_ecsq_il_decode_bf16" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, u64) -> i32;
    silu_mul: "atse_cuda_silu_mul" => fn(Ctx, u64, u64, u64, u64, i32) -> i32;
    add: "atse_cuda_add" => fn(Ctx, u64, u64, u64) -> i32;
    embedding: "atse_cuda_embedding" => fn(Ctx, u64, u64, u64, i32, i32, i32) -> i32;
    argmax: "atse_cuda_argmax" => fn(Ctx, u64, u64, i32, i32) -> i32;
    lse_update: "atse_cuda_lse_update" => fn(Ctx, u64, i32, i32, i32, u64, u64) -> i32;
    topk_update: "atse_cuda_topk_update" => fn(Ctx, u64, i32, i32, i32, i32, u64, u64) -> i32;
    dequant_bf16: "atse_cuda_dequant_bf16" => fn(Ctx, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
    qgemv: "atse_cuda_qgemv" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
    graph_begin: "atse_cuda_graph_begin" => fn(Ctx) -> i32;
    graph_end: "atse_cuda_graph_end" => fn(Ctx, *mut u64) -> i32;
    graph_abort: "atse_cuda_graph_abort" => fn(Ctx);
    graph_launch: "atse_cuda_graph_launch" => fn(Ctx, u64) -> i32;
    graph_destroy: "atse_cuda_graph_destroy" => fn(u64);
    @optional {
        nra_mmq_supported: "atse_cuda_nra_mmq_supported" => fn(i32, i32, i32, i32) -> i32;
        nra_mmq_quant: "atse_cuda_nra_mmq_quant" => fn(Ctx, u64, u64, u64, i32, i32, i32) -> i32;
        nra_mmq_gemm: "atse_cuda_nra_mmq_gemm" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32) -> i32;
        q8_i8_supported: "atse_cuda_q8_i8_supported" => fn(i32, i32, i32, i32) -> i32;
        q8_i8_gemv: "atse_cuda_q8_i8_gemv" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32) -> i32;
        nra_q8_gemv_parts: "atse_cuda_nra_q8_gemv_parts" => fn(Ctx, u64, u64, i32, *const u64, *const u64, *const u64, *const i32, i32, i32, i32, i32) -> i32;
        q8_res_override: "atse_cuda_q8_res_override" => fn(i32) -> i32;
        set_rope_freqs: "atse_cuda_set_rope_freqs" => fn(Ctx, u64, i32, f32) -> i32;
        kv_fakequant: "atse_cuda_kv_fakequant" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, i32, f32) -> i32;
        attention_flash_tc: "atse_cuda_attention_flash_tc" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        attention_flash_tc_kvc8: "atse_cuda_attention_flash_tc_kvc8" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        kvc8_bytes: "atse_cuda_kvc8_bytes" => fn(i32, i32, i32) -> u64;
        kvc8_v_bits: "atse_cuda_kvc8_v_bits" => fn(i32) -> i32;
        kvc8_v_bytes: "atse_cuda_kvc8_v_bytes" => fn(i32, i32, i32, i32) -> u64;
        kvc8_store: "atse_cuda_kvc8_store" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        kvc8_reopen: "atse_cuda_kvc8_reopen" => fn(Ctx, u64, i32, i32, i32) -> i32;
        kvc8_qkr: "atse_cuda_kvc8_qkr" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, f32, f32) -> i32;
        kvc8_dequant: "atse_cuda_kvc8_dequant" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        kvc8_attention: "atse_cuda_kvc8_attention" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        qk_norm_rope_kv: "atse_cuda_qk_norm_rope_kv" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, f32, f32, i32) -> i32;
        fp8_scratch_bytes: "atse_cuda_fp8_scratch_bytes" => fn(i32, i32, i32) -> u64;
        nra_fp8_linear: "atse_cuda_nra_fp8_linear" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32, u64, u64, i32) -> i32;
        nra_q8_gemv_mt: "atse_cuda_nra_q8_gemv_mt" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32) -> i32;
        draft_pick: "atse_cuda_draft_pick" => fn(Ctx, u64, u64, i32, i32) -> i32;
        q8_i8_gemv_first: "atse_cuda_q8_i8_gemv_first" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        q8_i8_gemv_mt: "atse_cuda_q8_i8_gemv_mt" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        nra_tc_small: "atse_cuda_nra_tc_small" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32, i32) -> i32;
        moe_b4_scratch: "atse_cuda_moe_b4_scratch" => fn(i32, i32, i32, i32) -> i64;
        moe_tab_words: "atse_cuda_moe_tab_words" => fn() -> i32;
        moe_cold_skip: "atse_cuda_moe_cold_skip" => fn() -> i32;
        moe_sub6: "atse_cuda_moe_sub6" => fn() -> i32;
        moe_uneven5: "atse_cuda_moe_uneven5" => fn() -> i32;
        moe_dot4: "atse_cuda_moe_dot4" => fn() -> i32;
        moe_gemm: "atse_cuda_moe_gemm" => fn(Ctx) -> i32;
        side_h2d: "atse_cuda_side_h2d" => fn(Ctx, u64, *const c_void, u64) -> i32;
        side_join: "atse_cuda_side_join" => fn(Ctx) -> i32;
        side_mark: "atse_cuda_side_mark" => fn(Ctx) -> i32;
        side_put: "atse_cuda_side_put" => fn(Ctx, u64, *const c_void, u64, i32) -> i32;
        side_wait: "atse_cuda_side_wait" => fn(Ctx, i32) -> i32;
        moe_post: "atse_cuda_moe_post" => fn(Ctx, u64, u64, u64, i32, i32, u64, u64) -> i32;
        fork: "atse_cuda_fork" => fn(Ctx, i32) -> i32;
        unfork: "atse_cuda_unfork" => fn(Ctx) -> i32;
        join: "atse_cuda_join" => fn(Ctx) -> i32;
        side_h2d_many: "atse_cuda_side_h2d_many" => fn(Ctx, i32, *const u64, *const *const c_void, *const u64) -> i32;
        flush: "atse_cuda_flush" => fn(Ctx) -> i32;
        moe_take: "atse_cuda_moe_take" => fn(Ctx, u64, u64, i32, u64, u64) -> i32;
        moe_route: "atse_cuda_moe_route" => fn(Ctx, u64, u64, i32, i32, i32, i32, u64, u64, u64) -> i32;
        moe_b4_decode: "atse_cuda_moe_b4_decode" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, u64, u64, u64, u64) -> i32;
        q8_mt_max_rows: "atse_cuda_q8_mt_max_rows" => fn() -> i32;
        q8_i8_gemm_tc: "atse_cuda_q8_i8_gemm_tc" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        q8_i8_gemm_tc_half: "atse_cuda_q8_i8_gemm_tc_half" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        attention_set_q8out: "atse_cuda_attention_set_q8out" => fn(u64, i32, u64) -> i32;
        add_norm_q8: "atse_cuda_add_norm_q8" => fn(Ctx, u64, u64, u64, u64, f32, i32, u64, i32, *const u64, *const i32) -> i32;
        silu_q8: "atse_cuda_silu_q8" => fn(Ctx, u64, u64, u64, i32, i32, u64) -> i32;
        nra_q8_gemv_parts_mixed_nq: "atse_cuda_nra_q8_gemv_parts_mixed_nq" => fn(Ctx, u64, i32, *const u64, *const u64, *const u64, *const i32, *const i32, *const i32, i32, i32) -> i32;
        nra_q8_gemv_parts_mixed: "atse_cuda_nra_q8_gemv_parts_mixed" => fn(Ctx, u64, u64, i32, *const u64, *const u64, *const u64, *const i32, *const i32, *const i32, i32, i32) -> i32;
        mmq_res_override: "atse_cuda_mmq_res_override" => fn(i32) -> i32;
        mmq_actres_override: "atse_cuda_mmq_actres_override" => fn(i32) -> i32;
        mmq_kernel_override: "atse_cuda_mmq_kernel_override" => fn(i32) -> i32;
        nra_q8_supported: "atse_cuda_nra_q8_supported" => fn(i32, i32, i32, i32) -> i32;
        nra_q8_gemv: "atse_cuda_nra_q8_gemv" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
        // hybrid models (kernels/hybrid.cu, 2026-12-02)
        hyb_qk_rope_kv: "atse_cuda_hyb_qk_rope_kv" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, f32, f32) -> i32;
        hyb_attn_gate: "atse_cuda_hyb_attn_gate" => fn(Ctx, u64, u64, i32, i32, i32) -> i32;
        hyb_conv_silu: "atse_cuda_hyb_conv_silu" => fn(Ctx, u64, u64, u64, u64, i32, i32) -> i32;
        hyb_l2norm_qk: "atse_cuda_hyb_l2norm_qk" => fn(Ctx, u64, i32, i32, i32) -> i32;
        hyb_gbeta: "atse_cuda_hyb_gbeta" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32) -> i32;
        hyb_delta_rule: "atse_cuda_hyb_delta_rule" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        q8_i4_scratch_bytes: "atse_cuda_q8_i4_scratch_bytes" => fn(i32) -> u64;
        q8_i4_gemv: "atse_cuda_q8_i4_gemv" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        q8_i4_gemv_mt: "atse_cuda_q8_i4_gemv_mt" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        q8_i4_gemm_tc: "atse_cuda_q8_i4_gemm_tc" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        embed_quant: "atse_cuda_embed_quant" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        embed_quant6: "atse_cuda_embed_quant6" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32) -> i32;
        hyb_attn_decode_scratch_bytes: "atse_cuda_hyb_attn_decode_scratch_bytes" => fn(i32, i32) -> u64;
        hyb_attn_decode: "atse_cuda_hyb_attn_decode" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        hyb_gated_norm: "atse_cuda_hyb_gated_norm" => fn(Ctx, u64, u64, u64, i32, i32, i32, i32, f32) -> i32;
        // 2026-12-05 (UNTESTED): delta rule with an explicit kernel choice; 8-bit KV cache for head_dim 256
        hyb_delta_rule_mode: "atse_cuda_hyb_delta_rule_mode" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_kv8_bytes: "atse_cuda_hyb_kv8_bytes" => fn(i32, i32, i32) -> u64;
        hyb_qk_rope_kv8: "atse_cuda_hyb_qk_rope_kv8" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, f32, f32) -> i32;
        hyb_kv8_attn_decode: "atse_cuda_hyb_kv8_attn_decode" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        hyb_kv8_dequant: "atse_cuda_hyb_kv8_dequant" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        hyb_kv8_reopen: "atse_cuda_hyb_kv8_reopen" => fn(Ctx, u64, i32, i32, i32) -> i32;
        // 2026-12-09: long-context packed KV cache (kernels/hybrid_long.cu) and the rope-only pass it uses
        hyb_qk_rope_kout: "atse_cuda_hyb_qk_rope_kout" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, f32, f32) -> i32;
        hyb_kvq_bytes: "atse_cuda_hyb_kvq_bytes" => fn(i32, i32, i32, i32, i32) -> u64;
        hyb_kvq_decode_scratch_bytes: "atse_cuda_hyb_kvq_decode_scratch_bytes" => fn(i32, i32) -> u64;
        hyb_kvq_store: "atse_cuda_hyb_kvq_store" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        hyb_kvq_attn_decode: "atse_cuda_hyb_kvq_attn_decode" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_attn_prefill_ok: "atse_cuda_hyb_attn_prefill_ok" => fn(Ctx, i32, i32) -> i32;
        hyb_attn_prefill: "atse_cuda_hyb_attn_prefill" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32) -> i32;
        hyb_kvq_attn_prefill: "atse_cuda_hyb_kvq_attn_prefill" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_kvq_dequant: "atse_cuda_hyb_kvq_dequant" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_kvq_reopen: "atse_cuda_hyb_kvq_reopen" => fn(Ctx, u64, i32, i32, i32, i32) -> i32;
        // MoE / GLM-4.5 (kernels/moe.cu, 2026-12-12)
        add_bias: "atse_cuda_add_bias" => fn(Ctx, u64, u64, i32, i32) -> i32;
        rope_partial: "atse_cuda_rope_partial" => fn(Ctx, u64, u64, i32, i32, i32, i32, f32) -> i32;
        gather_rows: "atse_cuda_gather_rows" => fn(Ctx, u64, u64, u64, i32, i32) -> i32;
        scatter_add_scaled: "atse_cuda_scatter_add_scaled" => fn(Ctx, u64, u64, u64, u64, i32, i32) -> i32;
        hyb_conv_silu_batch: "atse_cuda_hyb_conv_silu_batch" => fn(Ctx, u64, u64, u64, u64, i32, i32) -> i32;
        hyb_state_elem_bytes: "atse_cuda_hyb_state_elem_bytes" => fn() -> i32;
        hyb_conv_silu_snap: "atse_cuda_hyb_conv_silu_snap" => fn(Ctx, u64, u64, u64, u64, i32, i32, u64) -> i32;
        hyb_delta_rule_snap: "atse_cuda_hyb_delta_rule_snap" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, u64) -> i32;
        hyb_delta_rule_batch: "atse_cuda_hyb_delta_rule_batch" => fn(Ctx, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_qk_rope_kv_batch: "atse_cuda_hyb_qk_rope_kv_batch" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, f32, f32) -> i32;
        hyb_attn_decode_batch: "atse_cuda_hyb_attn_decode_batch" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_kv8_store_batch: "atse_cuda_hyb_kv8_store_batch" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32) -> i32;
        hyb_kv8_attn_decode_batch: "atse_cuda_hyb_kv8_attn_decode_batch" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        // hyper-connection hybrid models (kernels/hc.cu, 2026-12-24)
        hc_spread: "atse_cuda_hc_spread" => fn(Ctx, u64, u64, i32, i32, i32) -> i32;
        vis_norm: "atse_cuda_vis_norm" => fn(Ctx, u64, u64, u64, u64, i32, i32, f32) -> i32;
        vis_act: "atse_cuda_vis_act" => fn(Ctx, u64, u64, u64, i32, i32, i32) -> i32;
        vis_add: "atse_cuda_vis_add" => fn(Ctx, u64, u64, u64, i32, i32) -> i32;
        vis_qkv: "atse_cuda_vis_qkv" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32, f32) -> i32;
        vis_attn: "atse_cuda_vis_attn" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32) -> i32;
        vis_put: "atse_cuda_vis_put" => fn(Ctx, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hyb_rope_rows: "atse_cuda_hyb_rope_rows" => fn(Ctx, u64, u64, i32, i32) -> i32;
        hc_ngram_rows: "atse_cuda_hc_ngram_rows" => fn(Ctx, u64, u64, i32, i32, i32) -> i32;
        hc_norm: "atse_cuda_hc_norm" => fn(Ctx, u64, u64, u64, i32, i32, i32, f32) -> i32;
        hc_norm_half: "atse_cuda_hc_norm_half" => fn(Ctx, u64, u64, u64, i32, i32, i32, f32) -> i32;
        hc_mix_half: "atse_cuda_hc_mix_half" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32) -> i32;
        hc_act: "atse_cuda_hc_act" => fn(Ctx, u64, i32, i32, i32) -> i32;
        hc_mix: "atse_cuda_hc_mix" => fn(Ctx, u64, u64, u64, u64, u64, i32, i32, i32) -> i32;
        hc_add: "atse_cuda_hc_add" => fn(Ctx, u64, u64, u64, i32, i32, i32) -> i32;
        hc_ple: "atse_cuda_hc_ple" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32) -> i32;
        hc_ple_back: "atse_cuda_hc_ple_back" => fn(Ctx, u64, i32, i32) -> i32;
        hc_gated_norm: "atse_cuda_hc_gated_norm" => fn(Ctx, u64, u64, u64, i32, i32, i32, f32) -> i32;
        hc_qsa_index: "atse_cuda_hc_qsa_index" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, f32, f32) -> i32;
        hc_qsa_attn: "atse_cuda_hc_qsa_attn" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        hc_qsa_attn8: "atse_cuda_hc_qsa_attn8" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
        hc_qsa_mask: "atse_cuda_hc_qsa_mask" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32) -> i32;
        hyb_attn_prefill_mask: "atse_cuda_hyb_attn_prefill_mask" => fn(Ctx, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32) -> i32;
        hc_mix1: "atse_cuda_hc_mix1" => fn(Ctx, u64, u64, u64, i32, u64, i32, u64, u64, u64, u64, i32, i32, i32, i32, f32) -> i32;
        hc_qsa_step: "atse_cuda_hc_qsa_step" => fn(Ctx, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32, i32, i32) -> i32;
    }
}

/// Open the library. On Windows, dependent DLLs (cuBLAS) are resolved from
/// the library's own directory.
fn open(path: &Path) -> Result<libloading::Library, libloading::Error> {
    #[cfg(windows)]
    {
        use libloading::os::windows::{Library, LOAD_WITH_ALTERED_SEARCH_PATH};
        // SAFETY: loading runs the DLL's initializers; atse_cuda.dll's are the
        // CUDA runtime's static initializers, which are safe to run.
        unsafe { Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH).map(Into::into) }
    }
    #[cfg(not(windows))]
    {
        // SAFETY: as above.
        unsafe { libloading::Library::new(path) }
    }
}
