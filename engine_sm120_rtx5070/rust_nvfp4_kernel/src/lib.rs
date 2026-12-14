#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::arch::x86_64::*;
use core::panic::PanicInfo;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    loop {
        core::hint::spin_loop();
    }
}

extern "C" {
    fn expf(x: f32) -> f32;
    fn tanhf(x: f32) -> f32;
}

pub const QK_NVFP4: usize = 64;
pub const MAX_T: usize = 8;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SwiGlu {
    pub limit: f32,
    pub gate_softcap: f32,
    pub up_softcap: f32,
    pub gelu: bool,
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlockNvfp4 {
    pub d: [u8; 4],
    pub qs: [u8; 32],
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

/// Pre-unpacked Q8_0 pair for one NVFP4 block (96 bytes, 32-byte aligned).
/// Stored per-token (`tb[ib]`, 3 KiB for n=2048, 768 B for n=512) so a layer unpacks
/// each unique token activation ONCE and every expert/slice shares the read-only pointer.
#[repr(C, align(32))]
#[derive(Copy, Clone)]
pub struct TokBlk {
    pub ya: __m256i,
    pub yb: __m256i,
    pub d: __m256,
}

const fn make_scale_lut() -> [f32; 128] {
    let mut v = [0.0f32; 128];
    let mut x = 0u32;
    while x < 128 {
        let e = x >> 3;
        let m = x & 7;
        if x == 0 || x == 0x7F {
            v[x as usize] = 0.0;
        } else if e == 0 {
            v[x as usize] = (m as f32) * (1.0 / 1024.0);
        } else {
            v[x as usize] = f32::from_bits(((e + 119) << 23) | (m << 20));
        }
        x += 1;
    }
    v
}

static SCALE_LUT: [f32; 128] = make_scale_lut();

#[repr(align(16))]
struct Align16([i8; 16]);
static KVALUES_FP4: Align16 = Align16([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);

#[inline(always)]
unsafe fn swiglu_eval(s: &SwiGlu, mut g: f32, mut u: f32) -> f32 {
    if s.gelu {
        return 0.5 * g * (1.0 + tanhf(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
    }
    if s.gate_softcap > 0.0 {
        let uc = if s.up_softcap > 0.0 {
            s.up_softcap * tanhf(u / s.up_softcap)
        } else {
            u
        };
        return (s.gate_softcap * tanhf(g / s.gate_softcap)) * (1.0 / (1.0 + expf(-g))) * uc;
    }
    if s.limit > 0.0 {
        if g > s.limit {
            g = s.limit;
        }
        if u > s.limit {
            u = s.limit;
        } else if u < -s.limit {
            u = -s.limit;
        }
    }
    (g / (1.0 + expf(-g))) * u
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn h2f(h: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
}

#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum8(x: __m256) -> f32 {
    let mut res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    _mm_cvtss_f32(res)
}

#[target_feature(enable = "avx2,fma,avxvnni")]
#[inline]
unsafe fn vpdpbusd_zero(u: __m256i, s: __m256i) -> __m256i {
    let mut acc = _mm256_setzero_si256();
    core::arch::asm!(
        "{{vex}} vpdpbusd {acc}, {u}, {s}",
        acc = inout(ymm_reg) acc,
        u = in(ymm_reg) u,
        s = in(ymm_reg) s,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// Unpack ONE Q8_0 activation vector (`nb` NVFP4 blocks = `2*nb` Q8_0 blocks) into `dst[0..nb]`.
#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe extern "C" fn rust_nvfp4_prep_one(act: *const u8, nb: i32, dst: *mut TokBlk) {
    let y = act as *const BlockQ8_0;
    let nb_u = nb as usize;
    for ib in 0..nb_u {
        let b0 = &*y.add(2 * ib);
        let b1 = &*y.add(2 * ib + 1);
        let y0 = _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i);
        let y1 = _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i);
        let out = &mut *dst.add(ib);
        out.ya = _mm256_permute2x128_si256(y0, y1, 0x20);
        out.yb = _mm256_permute2x128_si256(y0, y1, 0x31);
        let d0 = _mm_set1_ps(h2f(b0.d));
        let d1 = _mm_set1_ps(h2f(b1.d));
        out.d = _mm256_insertf128_ps(_mm256_castps128_ps256(d0), d1, 1);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn accum_row_t1(
    blk: &BlockNvfp4,
    values: __m256i,
    m4b: __m256i,
    ya: __m256i,
    yb: __m256i,
    d: __m256,
    acc: &mut __m256,
) {
    let q = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
    let lo = _mm256_and_si256(q, m4b);
    let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);

    let wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
    let aa = _mm256_sign_epi8(wa, wa);
    let pa = vpdpbusd_zero(aa, _mm256_sign_epi8(ya, wa));
    let sa = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[0] & 0x7F) as usize))),
        _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[2] & 0x7F) as usize)),
        1,
    );
    *acc = _mm256_fmadd_ps(_mm256_mul_ps(d, sa), _mm256_cvtepi32_ps(pa), *acc);

    let wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
    let ab = _mm256_sign_epi8(wb, wb);
    let pb = vpdpbusd_zero(ab, _mm256_sign_epi8(yb, wb));
    let sb = _mm256_insertf128_ps(
        _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[1] & 0x7F) as usize))),
        _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[3] & 0x7F) as usize)),
        1,
    );
    *acc = _mm256_fmadd_ps(_mm256_mul_ps(d, sb), _mm256_cvtepi32_ps(pb), *acc);
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn rows4_dot_t1(
    w0: *const BlockNvfp4,
    w1: *const BlockNvfp4,
    w2: *const BlockNvfp4,
    w3: *const BlockNvfp4,
    nb: usize,
    tb0: *const TokBlk,
    out: &mut [f32; 4],
) {
    let v128 = _mm_load_si128(KVALUES_FP4.0.as_ptr() as *const __m128i);
    let values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    let m4b = _mm256_set1_epi8(0x0f);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    for ib in 0..nb {
        let tk = &*tb0.add(ib);
        let ya = tk.ya;
        let yb = tk.yb;
        let d = tk.d;
        accum_row_t1(&*w0.add(ib), values, m4b, ya, yb, d, &mut a0);
        accum_row_t1(&*w1.add(ib), values, m4b, ya, yb, d, &mut a1);
        accum_row_t1(&*w2.add(ib), values, m4b, ya, yb, d, &mut a2);
        accum_row_t1(&*w3.add(ib), values, m4b, ya, yb, d, &mut a3);
    }
    out[0] = hsum8(a0);
    out[1] = hsum8(a1);
    out[2] = hsum8(a2);
    out[3] = hsum8(a3);
}

/// Zero-spill 2-row dot for K in {1, 2, 3, 4} (2*K <= 8 accumulators -> <= 14 YMM live, ZERO spills).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn rows2_dot_k<const K: usize>(
    w0: *const BlockNvfp4,
    w1: *const BlockNvfp4,
    nb: usize,
    tbs: [*const TokBlk; K],
    out0: &mut [f32; MAX_T],
    out1: &mut [f32; MAX_T],
    t_off: usize,
) {
    let v128 = _mm_load_si128(KVALUES_FP4.0.as_ptr() as *const __m128i);
    let values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    let m4b = _mm256_set1_epi8(0x0f);
    let mut a0 = [_mm256_setzero_ps(); K];
    let mut a1 = [_mm256_setzero_ps(); K];

    for ib in 0..nb {
        // Row 0
        {
            let blk = &*w0.add(ib);
            let q = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
            let lo = _mm256_and_si256(q, m4b);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            let wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
            let aa = _mm256_sign_epi8(wa, wa);
            let sa = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[0] & 0x7F) as usize))),
                _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[2] & 0x7F) as usize)),
                1,
            );
            for t in 0..K {
                let tkt = &*tbs[t].add(ib);
                let pa = vpdpbusd_zero(aa, _mm256_sign_epi8(tkt.ya, wa));
                a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sa), _mm256_cvtepi32_ps(pa), a0[t]);
            }
            let wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
            let ab = _mm256_sign_epi8(wb, wb);
            let sb = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[1] & 0x7F) as usize))),
                _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[3] & 0x7F) as usize)),
                1,
            );
            for t in 0..K {
                let tkt = &*tbs[t].add(ib);
                let pb = vpdpbusd_zero(ab, _mm256_sign_epi8(tkt.yb, wb));
                a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sb), _mm256_cvtepi32_ps(pb), a0[t]);
            }
        }
        // Row 1
        {
            let blk = &*w1.add(ib);
            let q = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
            let lo = _mm256_and_si256(q, m4b);
            let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
            let wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
            let aa = _mm256_sign_epi8(wa, wa);
            let sa = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[0] & 0x7F) as usize))),
                _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[2] & 0x7F) as usize)),
                1,
            );
            for t in 0..K {
                let tkt = &*tbs[t].add(ib);
                let pa = vpdpbusd_zero(aa, _mm256_sign_epi8(tkt.ya, wa));
                a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sa), _mm256_cvtepi32_ps(pa), a1[t]);
            }
            let wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
            let ab = _mm256_sign_epi8(wb, wb);
            let sb = _mm256_insertf128_ps(
                _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[1] & 0x7F) as usize))),
                _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[3] & 0x7F) as usize)),
                1,
            );
            for t in 0..K {
                let tkt = &*tbs[t].add(ib);
                let pb = vpdpbusd_zero(ab, _mm256_sign_epi8(tkt.yb, wb));
                a1[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sb), _mm256_cvtepi32_ps(pb), a1[t]);
            }
        }
    }
    for t in 0..K {
        out0[t_off + t] = hsum8(a0[t]);
        out1[t_off + t] = hsum8(a1[t]);
    }
}

/// Zero-spill 1-row dot for K in {1, 2, 3, 4} (<= 4 accumulators -> ZERO spills).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn row1_dot_k<const K: usize>(
    w0: *const BlockNvfp4,
    nb: usize,
    tbs: [*const TokBlk; K],
    out0: &mut [f32; MAX_T],
    t_off: usize,
) {
    let v128 = _mm_load_si128(KVALUES_FP4.0.as_ptr() as *const __m128i);
    let values = _mm256_inserti128_si256(_mm256_castsi128_si256(v128), v128, 1);
    let m4b = _mm256_set1_epi8(0x0f);
    let mut a0 = [_mm256_setzero_ps(); K];

    for ib in 0..nb {
        let blk = &*w0.add(ib);
        let q = _mm256_loadu_si256(blk.qs.as_ptr() as *const __m256i);
        let lo = _mm256_and_si256(q, m4b);
        let hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
        let wa = _mm256_shuffle_epi8(values, _mm256_unpacklo_epi64(lo, hi));
        let aa = _mm256_sign_epi8(wa, wa);
        let sa = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[0] & 0x7F) as usize))),
            _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[2] & 0x7F) as usize)),
            1,
        );
        for t in 0..K {
            let tkt = &*tbs[t].add(ib);
            let pa = vpdpbusd_zero(aa, _mm256_sign_epi8(tkt.ya, wa));
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sa), _mm256_cvtepi32_ps(pa), a0[t]);
        }
        let wb = _mm256_shuffle_epi8(values, _mm256_unpackhi_epi64(lo, hi));
        let ab = _mm256_sign_epi8(wb, wb);
        let sb = _mm256_insertf128_ps(
            _mm256_castps128_ps256(_mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[1] & 0x7F) as usize))),
            _mm_broadcast_ss(SCALE_LUT.get_unchecked((blk.d[3] & 0x7F) as usize)),
            1,
        );
        for t in 0..K {
            let tkt = &*tbs[t].add(ib);
            let pb = vpdpbusd_zero(ab, _mm256_sign_epi8(tkt.yb, wb));
            a0[t] = _mm256_fmadd_ps(_mm256_mul_ps(tkt.d, sb), _mm256_cvtepi32_ps(pb), a0[t]);
        }
    }
    for t in 0..K {
        out0[t_off + t] = hsum8(a0[t]);
    }
}

/// Dispatch 2 rows for any NT in 1..=8 by tiling NT > 4 into two L1-resident passes (3+2, 3+3, 4+3, 4+4)
/// so the register file NEVER spills on AVX2 (peak <= 14 YMM for all NT=1..8).
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn rows2_dispatch(
    w0: *const BlockNvfp4,
    w1: *const BlockNvfp4,
    nb: usize,
    tbs: *const *const TokBlk,
    nt: i32,
    out0: &mut [f32; MAX_T],
    out1: &mut [f32; MAX_T],
) {
    match nt {
        1 => rows2_dot_k::<1>(w0, w1, nb, [*tbs], out0, out1, 0),
        2 => rows2_dot_k::<2>(w0, w1, nb, [*tbs, *tbs.add(1)], out0, out1, 0),
        3 => rows2_dot_k::<3>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, out1, 0),
        4 => rows2_dot_k::<4>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, out1, 0),
        5 => {
            rows2_dot_k::<3>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, out1, 0);
            rows2_dot_k::<2>(w0, w1, nb, [*tbs.add(3), *tbs.add(4)], out0, out1, 3);
        }
        6 => {
            rows2_dot_k::<3>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, out1, 0);
            rows2_dot_k::<3>(w0, w1, nb, [*tbs.add(3), *tbs.add(4), *tbs.add(5)], out0, out1, 3);
        }
        7 => {
            rows2_dot_k::<4>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, out1, 0);
            rows2_dot_k::<3>(w0, w1, nb, [*tbs.add(4), *tbs.add(5), *tbs.add(6)], out0, out1, 4);
        }
        8 => {
            rows2_dot_k::<4>(w0, w1, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, out1, 0);
            rows2_dot_k::<4>(w0, w1, nb, [*tbs.add(4), *tbs.add(5), *tbs.add(6), *tbs.add(7)], out0, out1, 4);
        }
        _ => {}
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn row1_dispatch(
    w0: *const BlockNvfp4,
    nb: usize,
    tbs: *const *const TokBlk,
    nt: i32,
    out0: &mut [f32; MAX_T],
) {
    match nt {
        1 => row1_dot_k::<1>(w0, nb, [*tbs], out0, 0),
        2 => row1_dot_k::<2>(w0, nb, [*tbs, *tbs.add(1)], out0, 0),
        3 => row1_dot_k::<3>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, 0),
        4 => row1_dot_k::<4>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, 0),
        5 => {
            row1_dot_k::<3>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, 0);
            row1_dot_k::<2>(w0, nb, [*tbs.add(3), *tbs.add(4)], out0, 3);
        }
        6 => {
            row1_dot_k::<3>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2)], out0, 0);
            row1_dot_k::<3>(w0, nb, [*tbs.add(3), *tbs.add(4), *tbs.add(5)], out0, 3);
        }
        7 => {
            row1_dot_k::<4>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, 0);
            row1_dot_k::<3>(w0, nb, [*tbs.add(4), *tbs.add(5), *tbs.add(6)], out0, 4);
        }
        8 => {
            row1_dot_k::<4>(w0, nb, [*tbs, *tbs.add(1), *tbs.add(2), *tbs.add(3)], out0, 0);
            row1_dot_k::<4>(w0, nb, [*tbs.add(4), *tbs.add(5), *tbs.add(6), *tbs.add(7)], out0, 4);
        }
        _ => {}
    }
}

/// Gate/Up rows using per-token pre-unpacked `tbs[0..nt]` (ZERO prep_tokens, ZERO __chkstk).
#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_nvfp4_256_gu_rows_tokptrs(
    blob: *const u8,
    gu_row: usize,
    up_off: usize,
    n: i32,
    sg: f32,
    su: f32,
    glu: *const SwiGlu,
    tbs: *const *const TokBlk,
    nt: i32,
    ff: *const *mut f32,
    r0: i32,
    r1: i32,
) {
    let nb = (n as usize) / QK_NVFP4;
    let g_cfg = &*glu;
    let fast_plain = !g_cfg.gelu && g_cfg.gate_softcap <= 0.0 && g_cfg.limit <= 0.0;
    let mut r = r0 as usize;
    let end = r1 as usize;
    if nt == 1 {
        let mut out4 = [0.0f32; 4];
        let dst = *ff;
        let tb0 = *tbs;
        while r + 2 <= end {
            if r + 3 < end {
                _mm_prefetch(blob.add((r + 2) * gu_row) as *const i8, _MM_HINT_T0);
                _mm_prefetch(blob.add(up_off + (r + 2) * gu_row) as *const i8, _MM_HINT_T0);
            }
            let g0 = blob.add(r * gu_row) as *const BlockNvfp4;
            let u0 = blob.add(up_off + r * gu_row) as *const BlockNvfp4;
            let g1 = blob.add((r + 1) * gu_row) as *const BlockNvfp4;
            let u1 = blob.add(up_off + (r + 1) * gu_row) as *const BlockNvfp4;
            rows4_dot_t1(g0, u0, g1, u1, nb, tb0, &mut out4);
            let v0 = if fast_plain {
                let g = out4[0] * sg;
                (g / (1.0 + expf(-g))) * (out4[1] * su)
            } else {
                swiglu_eval(g_cfg, out4[0] * sg, out4[1] * su)
            };
            let v1 = if fast_plain {
                let g = out4[2] * sg;
                (g / (1.0 + expf(-g))) * (out4[3] * su)
            } else {
                swiglu_eval(g_cfg, out4[2] * sg, out4[3] * su)
            };
            *dst.add(r) = v0;
            *dst.add(r + 1) = v1;
            r += 2;
        }
    }
    let mut g_res = [0.0f32; MAX_T];
    let mut u_res = [0.0f32; MAX_T];
    while r < end {
        if r + 1 < end {
            _mm_prefetch(blob.add((r + 1) * gu_row) as *const i8, _MM_HINT_T0);
            _mm_prefetch(blob.add(up_off + (r + 1) * gu_row) as *const i8, _MM_HINT_T0);
        }
        let g_ptr = blob.add(r * gu_row) as *const BlockNvfp4;
        let u_ptr = blob.add(up_off + r * gu_row) as *const BlockNvfp4;
        rows2_dispatch(g_ptr, u_ptr, nb, tbs, nt, &mut g_res, &mut u_res);
        for t in 0..(nt as usize) {
            let g = g_res[t] * sg;
            let u = u_res[t] * su;
            let v = if fast_plain {
                (g / (1.0 + expf(-g))) * u
            } else {
                swiglu_eval(g_cfg, g, u)
            };
            *(*ff.add(t)).add(r) = v;
        }
        r += 1;
    }
}

/// Down rows using per-token pre-unpacked `tbs[0..nt]` (ZERO prep_tokens, ZERO __chkstk).
#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_nvfp4_256_down_rows_tokptrs(
    w0: *const u8,
    row_bytes: usize,
    n: i32,
    sd: f32,
    tbs: *const *const TokBlk,
    nt: i32,
    out: *const *mut f32,
    r0: i32,
    r1: i32,
) {
    let nb = (n as usize) / QK_NVFP4;
    let mut r = r0 as usize;
    let end = r1 as usize;
    if nt == 1 {
        let mut out4 = [0.0f32; 4];
        let dst = *out;
        let tb0 = *tbs;
        while r + 4 <= end {
            if r + 7 < end {
                _mm_prefetch(w0.add((r + 4) * row_bytes) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w0.add((r + 6) * row_bytes) as *const i8, _MM_HINT_T0);
            }
            let p0 = w0.add(r * row_bytes) as *const BlockNvfp4;
            let p1 = w0.add((r + 1) * row_bytes) as *const BlockNvfp4;
            let p2 = w0.add((r + 2) * row_bytes) as *const BlockNvfp4;
            let p3 = w0.add((r + 3) * row_bytes) as *const BlockNvfp4;
            rows4_dot_t1(p0, p1, p2, p3, nb, tb0, &mut out4);
            *dst.add(r) = out4[0] * sd;
            *dst.add(r + 1) = out4[1] * sd;
            *dst.add(r + 2) = out4[2] * sd;
            *dst.add(r + 3) = out4[3] * sd;
            r += 4;
        }
    }
    let mut res0 = [0.0f32; MAX_T];
    let mut res1 = [0.0f32; MAX_T];
    while r + 2 <= end {
        if r + 3 < end {
            _mm_prefetch(w0.add((r + 2) * row_bytes) as *const i8, _MM_HINT_T0);
            _mm_prefetch(w0.add((r + 3) * row_bytes) as *const i8, _MM_HINT_T0);
        }
        let p0 = w0.add(r * row_bytes) as *const BlockNvfp4;
        let p1 = w0.add((r + 1) * row_bytes) as *const BlockNvfp4;
        rows2_dispatch(p0, p1, nb, tbs, nt, &mut res0, &mut res1);
        for t in 0..(nt as usize) {
            let dst = *out.add(t);
            *dst.add(r) = res0[t] * sd;
            *dst.add(r + 1) = res1[t] * sd;
        }
        r += 2;
    }
    while r < end {
        let p0 = w0.add(r * row_bytes) as *const BlockNvfp4;
        row1_dispatch(p0, nb, tbs, nt, &mut res0);
        for t in 0..(nt as usize) {
            *(*out.add(t)).add(r) = res0[t] * sd;
        }
        r += 1;
    }
}

/// Drop-in API using caller-provided thread_local scratch `scratch` (ZERO __chkstk, handles any n <= 16384).
#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_nvfp4_256_gu_rows_scratch(
    blob: *const u8,
    gu_row: usize,
    up_off: usize,
    n: i32,
    sg: f32,
    su: f32,
    glu: *const SwiGlu,
    act: *const *const u8,
    nt: i32,
    ff: *const *mut f32,
    r0: i32,
    r1: i32,
    scratch: *mut TokBlk,
) {
    let nb = (n as usize) / QK_NVFP4;
    let mut ptrs: [*const TokBlk; MAX_T] = [core::ptr::null(); MAX_T];
    let mut t0 = 0i32;
    while t0 < nt {
        let k = if nt - t0 < MAX_T as i32 { nt - t0 } else { MAX_T as i32 };
        for t in 0..(k as usize) {
            let dst = scratch.add(t * nb);
            rust_nvfp4_prep_one(*act.add(t0 as usize + t), nb as i32, dst);
            ptrs[t] = dst;
        }
        rust_nvfp4_256_gu_rows_tokptrs(
            blob,
            gu_row,
            up_off,
            n,
            sg,
            su,
            glu,
            ptrs.as_ptr(),
            k,
            ff.add(t0 as usize),
            r0,
            r1,
        );
        t0 += MAX_T as i32;
    }
}

#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_nvfp4_256_down_rows_scratch(
    w: *const u8,
    row_bytes: usize,
    n: i32,
    sd: f32,
    act: *const *const u8,
    nt: i32,
    out: *const *mut f32,
    r0: i32,
    r1: i32,
    scratch: *mut TokBlk,
) {
    let nb = (n as usize) / QK_NVFP4;
    let mut ptrs: [*const TokBlk; MAX_T] = [core::ptr::null(); MAX_T];
    let mut t0 = 0i32;
    while t0 < nt {
        let k = if nt - t0 < MAX_T as i32 { nt - t0 } else { MAX_T as i32 };
        for t in 0..(k as usize) {
            let dst = scratch.add(t * nb);
            rust_nvfp4_prep_one(*act.add(t0 as usize + t), nb as i32, dst);
            ptrs[t] = dst;
        }
        rust_nvfp4_256_down_rows_tokptrs(
            w,
            row_bytes,
            n,
            sd,
            ptrs.as_ptr(),
            k,
            out.add(t0 as usize),
            r0,
            r1,
        );
        t0 += MAX_T as i32;
    }
}

// ===========================================================================
// V12.3 FluidQ8 Rust LLVM 20 AVX-VNNI Q8_0 x Q8_0 Multi-Row / Fused SwiGLU
// ===========================================================================
pub const QK8_0: usize = 32;
pub const MAX_Q8_BLOCKS: usize = 64; // supports n <= 2048 (stack < 2.5 KiB, zero __chkstk)

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn q8_rows4_t1(
    p0: *const BlockQ8_0,
    p1: *const BlockQ8_0,
    p2: *const BlockQ8_0,
    p3: *const BlockQ8_0,
    nb: usize,
    y: *const BlockQ8_0,
    yd: *const f32,
    out4: &mut [f32; 4],
) {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for ib in 0..nb {
        let qy = _mm256_loadu_si256((*y.add(ib)).qs.as_ptr() as *const __m256i);
        let d_y = *yd.add(ib);

        let b0 = &*p0.add(ib);
        let qx0 = _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i);
        let ax0 = _mm256_sign_epi8(qx0, qx0);
        let sy0 = _mm256_sign_epi8(qy, qx0);
        let q0 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax0, sy0));
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(b0.d) * d_y), q0, a0);

        let b1 = &*p1.add(ib);
        let qx1 = _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i);
        let ax1 = _mm256_sign_epi8(qx1, qx1);
        let sy1 = _mm256_sign_epi8(qy, qx1);
        let q1 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax1, sy1));
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(b1.d) * d_y), q1, a1);

        let b2 = &*p2.add(ib);
        let qx2 = _mm256_loadu_si256(b2.qs.as_ptr() as *const __m256i);
        let ax2 = _mm256_sign_epi8(qx2, qx2);
        let sy2 = _mm256_sign_epi8(qy, qx2);
        let q2 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax2, sy2));
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(b2.d) * d_y), q2, a2);

        let b3 = &*p3.add(ib);
        let qx3 = _mm256_loadu_si256(b3.qs.as_ptr() as *const __m256i);
        let ax3 = _mm256_sign_epi8(qx3, qx3);
        let sy3 = _mm256_sign_epi8(qy, qx3);
        let q3 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax3, sy3));
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(h2f(b3.d) * d_y), q3, a3);
    }
    out4[0] = hsum8(a0);
    out4[1] = hsum8(a1);
    out4[2] = hsum8(a2);
    out4[3] = hsum8(a3);
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn q8_rows2_nt<const NT: usize>(
    p0: *const BlockQ8_0,
    p1: *const BlockQ8_0,
    nb: usize,
    ys: &[*const BlockQ8_0; MAX_T],
    yds: &[[f32; MAX_Q8_BLOCKS]; MAX_T],
    res0: &mut [f32; MAX_T],
    res1: &mut [f32; MAX_T],
) {
    let mut a0 = [_mm256_setzero_ps(); NT];
    let mut a1 = [_mm256_setzero_ps(); NT];
    for ib in 0..nb {
        let b0 = &*p0.add(ib);
        let xd0 = h2f(b0.d);
        let qx0 = _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i);
        let ax0 = _mm256_sign_epi8(qx0, qx0);

        let b1 = &*p1.add(ib);
        let xd1 = h2f(b1.d);
        let qx1 = _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i);
        let ax1 = _mm256_sign_epi8(qx1, qx1);

        for t in 0..NT {
            let qy = _mm256_loadu_si256((*ys[t].add(ib)).qs.as_ptr() as *const __m256i);
            let d_y = yds[t][ib];

            let sy0 = _mm256_sign_epi8(qy, qx0);
            let q0 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax0, sy0));
            a0[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * d_y), q0, a0[t]);

            let sy1 = _mm256_sign_epi8(qy, qx1);
            let q1 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax1, sy1));
            a1[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd1 * d_y), q1, a1[t]);
        }
    }
    for t in 0..NT {
        res0[t] = hsum8(a0[t]);
        res1[t] = hsum8(a1[t]);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn q8_row1_nt<const NT: usize>(
    p0: *const BlockQ8_0,
    nb: usize,
    ys: &[*const BlockQ8_0; MAX_T],
    yds: &[[f32; MAX_Q8_BLOCKS]; MAX_T],
    res0: &mut [f32; MAX_T],
) {
    let mut a0 = [_mm256_setzero_ps(); NT];
    for ib in 0..nb {
        let b0 = &*p0.add(ib);
        let xd0 = h2f(b0.d);
        let qx0 = _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i);
        let ax0 = _mm256_sign_epi8(qx0, qx0);
        for t in 0..NT {
            let qy = _mm256_loadu_si256((*ys[t].add(ib)).qs.as_ptr() as *const __m256i);
            let sy0 = _mm256_sign_epi8(qy, qx0);
            let q0 = _mm256_cvtepi32_ps(vpdpbusd_zero(ax0, sy0));
            a0[t] = _mm256_fmadd_ps(_mm256_set1_ps(xd0 * yds[t][ib]), q0, a0[t]);
        }
    }
    for t in 0..NT {
        res0[t] = hsum8(a0[t]);
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn q8_rows2_dispatch(
    p0: *const BlockQ8_0,
    p1: *const BlockQ8_0,
    nb: usize,
    ys: &[*const BlockQ8_0; MAX_T],
    yds: &[[f32; MAX_Q8_BLOCKS]; MAX_T],
    nt: usize,
    res0: &mut [f32; MAX_T],
    res1: &mut [f32; MAX_T],
) {
    match nt {
        1 => q8_rows2_nt::<1>(p0, p1, nb, ys, yds, res0, res1),
        2 => q8_rows2_nt::<2>(p0, p1, nb, ys, yds, res0, res1),
        3 => q8_rows2_nt::<3>(p0, p1, nb, ys, yds, res0, res1),
        4 => q8_rows2_nt::<4>(p0, p1, nb, ys, yds, res0, res1),
        5 => q8_rows2_nt::<5>(p0, p1, nb, ys, yds, res0, res1),
        6 => q8_rows2_nt::<6>(p0, p1, nb, ys, yds, res0, res1),
        7 => q8_rows2_nt::<7>(p0, p1, nb, ys, yds, res0, res1),
        _ => q8_rows2_nt::<8>(p0, p1, nb, ys, yds, res0, res1),
    }
}

#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
#[inline]
unsafe fn q8_row1_dispatch(
    p0: *const BlockQ8_0,
    nb: usize,
    ys: &[*const BlockQ8_0; MAX_T],
    yds: &[[f32; MAX_Q8_BLOCKS]; MAX_T],
    nt: usize,
    res0: &mut [f32; MAX_T],
) {
    match nt {
        1 => q8_row1_nt::<1>(p0, nb, ys, yds, res0),
        2 => q8_row1_nt::<2>(p0, nb, ys, yds, res0),
        3 => q8_row1_nt::<3>(p0, nb, ys, yds, res0),
        4 => q8_row1_nt::<4>(p0, nb, ys, yds, res0),
        5 => q8_row1_nt::<5>(p0, nb, ys, yds, res0),
        6 => q8_row1_nt::<6>(p0, nb, ys, yds, res0),
        7 => q8_row1_nt::<7>(p0, nb, ys, yds, res0),
        _ => q8_row1_nt::<8>(p0, nb, ys, yds, res0),
    }
}

#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_q8_0_256_gu_rows(
    blob: *const u8,
    gu_row: usize,
    up_off: usize,
    n: i32,
    glu: *const SwiGlu,
    act: *const *const u8,
    nt: i32,
    ff: *const *mut f32,
    r0: i32,
    r1: i32,
) {
    let nb = (n as usize) / QK8_0;
    if nt <= 0 || r0 >= r1 || nb == 0 || nb > MAX_Q8_BLOCKS {
        return;
    }
    let s = &*glu;
    let w_gate = blob;
    let w_up = blob.add(up_off);
    let mut t0 = 0usize;
    let nt_u = nt as usize;
    let mut ys: [*const BlockQ8_0; MAX_T] = [core::ptr::null(); MAX_T];
    let mut yds = [[0.0f32; MAX_Q8_BLOCKS]; MAX_T];
    let mut g_res = [0.0f32; MAX_T];
    let mut u_res = [0.0f32; MAX_T];
    let mut out4 = [0.0f32; 4];

    while t0 < nt_u {
        let k = if nt_u - t0 < MAX_T { nt_u - t0 } else { MAX_T };
        for t in 0..k {
            let yptr = *act.add(t0 + t) as *const BlockQ8_0;
            ys[t] = yptr;
            for ib in 0..nb {
                yds[t][ib] = h2f((*yptr.add(ib)).d);
            }
        }
        let mut r = r0 as usize;
        let end = r1 as usize;
        if k == 1 {
            let dst = *ff.add(t0);
            while r + 2 <= end {
                if r + 3 < end {
                    _mm_prefetch(w_gate.add((r + 2) * gu_row) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w_up.add((r + 2) * gu_row) as *const i8, _MM_HINT_T0);
                }
                q8_rows4_t1(
                    w_gate.add(r * gu_row) as *const BlockQ8_0,
                    w_up.add(r * gu_row) as *const BlockQ8_0,
                    w_gate.add((r + 1) * gu_row) as *const BlockQ8_0,
                    w_up.add((r + 1) * gu_row) as *const BlockQ8_0,
                    nb,
                    ys[0],
                    yds[0].as_ptr(),
                    &mut out4,
                );
                *dst.add(r) = swiglu_eval(s, out4[0], out4[1]);
                *dst.add(r + 1) = swiglu_eval(s, out4[2], out4[3]);
                r += 2;
            }
        }
        while r < end {
            if r + 1 < end {
                _mm_prefetch(w_gate.add((r + 1) * gu_row) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w_up.add((r + 1) * gu_row) as *const i8, _MM_HINT_T0);
            }
            q8_rows2_dispatch(
                w_gate.add(r * gu_row) as *const BlockQ8_0,
                w_up.add(r * gu_row) as *const BlockQ8_0,
                nb,
                &ys,
                &yds,
                k,
                &mut g_res,
                &mut u_res,
            );
            for t in 0..k {
                *(*ff.add(t0 + t)).add(r) = swiglu_eval(s, g_res[t], u_res[t]);
            }
            r += 1;
        }
        t0 += k;
    }
}

#[no_mangle]
#[target_feature(enable = "avx2,fma,f16c,avxvnni")]
pub unsafe extern "C" fn rust_q8_0_256_down_rows(
    w: *const u8,
    row_bytes: usize,
    n: i32,
    act: *const *const u8,
    nt: i32,
    out: *const *mut f32,
    r0: i32,
    r1: i32,
) {
    let nb = (n as usize) / QK8_0;
    if nt <= 0 || r0 >= r1 || nb == 0 || nb > MAX_Q8_BLOCKS {
        return;
    }
    let mut t0 = 0usize;
    let nt_u = nt as usize;
    let mut ys: [*const BlockQ8_0; MAX_T] = [core::ptr::null(); MAX_T];
    let mut yds = [[0.0f32; MAX_Q8_BLOCKS]; MAX_T];
    let mut res0 = [0.0f32; MAX_T];
    let mut res1 = [0.0f32; MAX_T];
    let mut out4 = [0.0f32; 4];

    while t0 < nt_u {
        let k = if nt_u - t0 < MAX_T { nt_u - t0 } else { MAX_T };
        for t in 0..k {
            let yptr = *act.add(t0 + t) as *const BlockQ8_0;
            ys[t] = yptr;
            for ib in 0..nb {
                yds[t][ib] = h2f((*yptr.add(ib)).d);
            }
        }
        let mut r = r0 as usize;
        let end = r1 as usize;
        if k == 1 {
            let dst = *out.add(t0);
            while r + 4 <= end {
                if r + 7 < end {
                    _mm_prefetch(w.add((r + 4) * row_bytes) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w.add((r + 5) * row_bytes) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w.add((r + 6) * row_bytes) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(w.add((r + 7) * row_bytes) as *const i8, _MM_HINT_T0);
                }
                q8_rows4_t1(
                    w.add(r * row_bytes) as *const BlockQ8_0,
                    w.add((r + 1) * row_bytes) as *const BlockQ8_0,
                    w.add((r + 2) * row_bytes) as *const BlockQ8_0,
                    w.add((r + 3) * row_bytes) as *const BlockQ8_0,
                    nb,
                    ys[0],
                    yds[0].as_ptr(),
                    &mut out4,
                );
                *dst.add(r) = out4[0];
                *dst.add(r + 1) = out4[1];
                *dst.add(r + 2) = out4[2];
                *dst.add(r + 3) = out4[3];
                r += 4;
            }
        }
        while r + 2 <= end {
            if r + 3 < end {
                _mm_prefetch(w.add((r + 2) * row_bytes) as *const i8, _MM_HINT_T0);
                _mm_prefetch(w.add((r + 3) * row_bytes) as *const i8, _MM_HINT_T0);
            }
            q8_rows2_dispatch(
                w.add(r * row_bytes) as *const BlockQ8_0,
                w.add((r + 1) * row_bytes) as *const BlockQ8_0,
                nb,
                &ys,
                &yds,
                k,
                &mut res0,
                &mut res1,
            );
            for t in 0..k {
                let dst = *out.add(t0 + t);
                *dst.add(r) = res0[t];
                *dst.add(r + 1) = res1[t];
            }
            r += 2;
        }
        while r < end {
            q8_row1_dispatch(
                w.add(r * row_bytes) as *const BlockQ8_0,
                nb,
                &ys,
                &yds,
                k,
                &mut res0,
            );
            for t in 0..k {
                *(*out.add(t0 + t)).add(r) = res0[t];
            }
            r += 1;
        }
        t0 += k;
    }
}
