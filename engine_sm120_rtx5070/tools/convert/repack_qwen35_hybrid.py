"""Build a hybrid Qwen3.5 .basalt pack combining:
  - Unscaled high-precision tensors from an existing Qwen3.5 .basalt pack (token_embd BF16,
    output F8_E4M3 + output.scale, output_norm, 24x GDN layers, 8x attn_q/k_norm, 15x mtp.*,
    tokenizer/*, vision/*)
  - Unscaled self-attention & MLP weights + matching norms from a clean Q4_K_M GGUF:
    8x attention attn_norm, 32x post_attention_norm, 32x self_attn.{q,k,v,output} (kept natively
    as Q4_K/Q6_K or promoted to Q8_0 for wgemm Q8P tensor cores), and 96x ffn_{gate,up,down}
    copied bit-for-bit as native Q4_K/Q6_K without re-quantization loss.

Keeping the 8 attention attn_norm and 32 post_attention_norm paired with Q4_K_M GGUF weights is
critical when the base .basalt came from an AWQ/SmoothQuant checkpoint where those 40 norms hold
channel scales folded into self_attn and MLP projections.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import re
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import ggufq  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
import model_file as mf  # noqa: E402
import model_sections as S  # noqa: E402


GEOM = {
    0: (1, 4, "F32"),
    1: (1, 2, "F16"),
    8: (32, 34, "Q8_0"),
    12: (256, 144, "Q4_K"),
    13: (256, 176, "Q5_K"),
    14: (256, 210, "Q6_K"),
    30: (1, 2, "BF16"),
}
NORM_TYPE_IDS = {0}
DENSE_LINEAR_TYPE_IDS = {8, 12, 13, 14}
K_QUANT_TYPE_IDS = {12, 13, 14}

ATTN_PROJ_RE = re.compile(r"^blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output)\.weight$")
MLP_PROJ_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate|ffn_up|ffn_down)\.weight$")
ATTN_NORM_RE = re.compile(r"^blk\.(\d+)\.attn_norm\.weight$")
POST_NORM_RE = re.compile(r"^blk\.(\d+)\.post_attention_norm\.weight$")


def gguf_tensor_bytes(t) -> int:
    if t.type_id not in GEOM:
        raise ValueError(f"Unsupported GGUF type_id {t.type_id} on tensor {t.name}")
    be, bb, _ = GEOM[t.type_id]
    if t.shape[0] % be != 0:
        raise ValueError(f"Tensor {t.name} row length {t.shape[0]} not divisible by block size {be}")
    n_elems = math.prod(int(d) for d in t.shape)
    return (n_elems // be) * bb


def dequant_gguf_to_q8_0(gg_path: pathlib.Path, gg: GGUFFile, t) -> tuple[bytes, int, str]:
    nbytes = gguf_tensor_bytes(t)
    if int(t.shape[0]) % 32 != 0:
        raise ValueError(f"Tensor {t.name} inner dim {t.shape[0]} must be divisible by 32 for Q8_0 packing")
    raw = np.fromfile(gg_path, dtype=np.uint8, count=nbytes, offset=gg.data_start + t.offset)
    if int(raw.nbytes) != nbytes:
        raise ValueError(f"Truncated read on GGUF tensor {t.name}: got {raw.nbytes} bytes, expected {nbytes}")
    shape = t.shape[::-1]
    if t.type_id == 8:
        return raw.tobytes(), 8, "Q8_0"
    qt_map = {
        12: ggufq.GGMLQuantizationType.Q4_K,
        13: ggufq.GGMLQuantizationType.Q5_K,
        14: ggufq.GGMLQuantizationType.Q6_K,
    }
    if t.type_id in qt_map:
        vals = ggufq.dequantize(raw, qt_map[t.type_id]).astype(np.float32).reshape(shape)
    elif t.type_id == 0:
        vals = np.frombuffer(raw.tobytes(), dtype="<f4").reshape(shape)
    elif t.type_id == 1:
        vals = np.frombuffer(raw.tobytes(), dtype="<f2").astype(np.float32).reshape(shape)
    elif t.type_id == 30:
        vals = S._bf16_to_f32(raw.view("<u2")).reshape(shape)
    else:
        raise ValueError(f"Cannot convert {t.name} type_id={t.type_id} to Q8_0")
    if not np.isfinite(vals).all():
        raise ValueError(f"Non-finite values encountered when dequantizing GGUF tensor {t.name}")
    q8 = S.q8_0(vals)
    expected = (math.prod(int(d) for d in t.shape) // 32) * 34
    if len(q8) != expected:
        raise ValueError(f"Q8_0 size mismatch for {t.name}: {len(q8)} vs {expected}")
    return q8, 8, "Q8_0"


def _require_gguf_tensor(gg_map: dict, name: str, info: dict, allowed_types: set[int]):
    """Validate existence, shape, and engine-compatible tensor type for a GGUF donor tensor."""
    tg = gg_map.get(name)
    if tg is None:
        raise ValueError(f"Missing required tensor in GGUF: {name}")
    if tg.type_id not in GEOM or tg.type_id not in allowed_types:
        tname = GEOM[tg.type_id][2] if tg.type_id in GEOM else str(tg.type_id)
        raise ValueError(f"Incompatible type {tname} ({tg.type_id}) on GGUF tensor {name}; expected {sorted(allowed_types)}")
    if tg.type_id in K_QUANT_TYPE_IDS and int(tg.shape[0]) % 256 != 0:
        raise ValueError(f"K-quant GGUF tensor {name} cols {tg.shape[0]} not divisible by 256")
    if list(tg.shape) != list(info["shape"]):
        raise ValueError(f"Shape mismatch for {name}: GGUF {list(tg.shape)} vs base {list(info['shape'])}")
    return tg


def _record_gguf_raw(gg_path: pathlib.Path, gg: GGUFFile, tg, parts: list, new_tensors: dict, names: list) -> None:
    """Append a byte-exact validated tensor slice from the GGUF source."""
    nbytes = gguf_tensor_bytes(tg)
    parts.append((str(gg_path), gg.data_start + tg.offset, nbytes))
    new_tensors[tg.name] = {
        "type": GEOM[tg.type_id][2],
        "type_id": tg.type_id,
        "shape": [int(d) for d in tg.shape],
        "bytes": nbytes,
    }
    names.append(tg.name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repack hybrid Qwen3.5 .basalt from base .basalt + clean Q4_K_M GGUF")
    ap.add_argument("--axteam", required=True, help="Source .basalt pack supplying BF16->Q8_0 GDN, embd, head, MTP, vision, tokenizer")
    ap.add_argument("--gguf", required=True, help="Clean Q4_K_M GGUF supplying unscaled self_attn/MLP weights & matching norms")
    ap.add_argument("--out", required=True, help="Output hybrid .basalt path")
    ap.add_argument("--attn-mode", choices=["native", "q8_0"], default="native",
                    help="Keep self_attn as GGUF native K-quants or promote once to Q8_0 (wgemm Q8P decode)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing --out")
    ap.add_argument("--verify", action="store_true", help="Verify all section SHA-256 checksums after write")
    args = ap.parse_args()

    t0 = time.time()
    ax_path = pathlib.Path(args.axteam)
    gg_path = pathlib.Path(args.gguf)
    out = pathlib.Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"error: {out} already exists (pass --force to overwrite)")

    ax_m = mf.ModelFile(str(ax_path))
    ax_meta = json.loads(ax_m.read("meta"))
    ax_gg_off, _ = ax_m.section("gguf")
    gguf_kv = ax_meta.get("gguf_kv") or {}
    if "qwen35.attention.recurrent_layers" not in gguf_kv:
        raise ValueError(f"{ax_path} missing gguf_kv['qwen35.attention.recurrent_layers'] (not a Qwen3.5 pack)")
    rec_layers = gguf_kv["qwen35.attention.recurrent_layers"]
    attn_layer_ids = {i for i, rec in enumerate(rec_layers) if not rec}

    gg = GGUFFile(str(gg_path))
    gg_map = {t.name: t for t in gg.tensors}

    ax_tensors = ax_meta["tensors"]
    replaced_bases: set[str] = set()
    for name in ax_tensors:
        if ATTN_PROJ_RE.match(name) or MLP_PROJ_RE.match(name):
            replaced_bases.add(name[:-len(".weight")])

    parts = []
    names = []
    new_tensors: dict[str, dict] = {}
    counts = {"ax_kept": 0, "gg_norms": 0, "gg_mlp_raw": 0, "gg_attn_raw": 0, "gg_attn_q8": 0, "dropped_scales": 0}

    for name, info in ax_tensors.items():
        if name.endswith(".scale") and name[:-len(".scale")] in replaced_bases:
            counts["dropped_scales"] += 1
            continue

        m_an = ATTN_NORM_RE.match(name)
        m_pn = POST_NORM_RE.match(name)
        m_ap = ATTN_PROJ_RE.match(name)
        m_mp = MLP_PROJ_RE.match(name)

        use_gguf_norm = (m_an is not None and int(m_an.group(1)) in attn_layer_ids) or (m_pn is not None)
        if use_gguf_norm:
            tg = _require_gguf_tensor(gg_map, name, info, NORM_TYPE_IDS)
            _record_gguf_raw(gg_path, gg, tg, parts, new_tensors, names)
            counts["gg_norms"] += 1
        elif m_mp is not None:
            tg = _require_gguf_tensor(gg_map, name, info, DENSE_LINEAR_TYPE_IDS)
            _record_gguf_raw(gg_path, gg, tg, parts, new_tensors, names)
            counts["gg_mlp_raw"] += 1
        elif m_ap is not None:
            if args.attn_mode == "q8_0":
                tg = _require_gguf_tensor(gg_map, name, info, set(GEOM.keys()))
                q8_bytes, tid, tname = dequant_gguf_to_q8_0(gg_path, gg, tg)
                parts.append(q8_bytes)
                new_tensors[name] = {
                    "type": tname,
                    "type_id": tid,
                    "shape": [int(d) for d in tg.shape],
                    "bytes": len(q8_bytes),
                }
                names.append(name)
                counts["gg_attn_q8"] += 1
            else:
                tg = _require_gguf_tensor(gg_map, name, info, DENSE_LINEAR_TYPE_IDS)
                _record_gguf_raw(gg_path, gg, tg, parts, new_tensors, names)
                counts["gg_attn_raw"] += 1
        else:
            parts.append((str(ax_path), ax_gg_off + info["offset"], info["bytes"]))
            new_tensors[name] = {
                "type": info["type"],
                "type_id": info["type_id"],
                "shape": list(info["shape"]),
                "bytes": info["bytes"],
            }
            names.append(name)
            counts["ax_kept"] += 1

    print(f"Plan ready ({time.time() - t0:.2f}s): {counts}")

    partial, w = S.stage_pack(out)
    ok = False
    try:
        for sec_name in ax_m.names():
            if sec_name in ("gguf", "meta"):
                continue
            off, sz = ax_m.section(sec_name)
            w.add_file(sec_name, str(ax_path), off, sz)

        t_gg = time.time()
        offs = w.add_parts("gguf", parts, mf.TENSOR_ALIGN)
        for name, off in zip(names, offs):
            new_tensors[name]["offset"] = off
        print(f"Wrote gguf section ({w.entries[-1][2] / (1 << 30):.3f} GiB) in {time.time() - t_gg:.2f}s")

        new_meta = copy.deepcopy(ax_meta)
        model_label = f"Qwen3.5-9B Hybrid Q4_K_M ({args.attn_mode} attn) + BF16-GDN"
        new_meta["name"] = model_label
        new_meta["gguf_kv"]["general.name"] = model_label
        new_meta["gguf_kv"]["general.file_type"] = 15
        new_meta["tensors"] = new_tensors
        new_meta["hybrid_repack"] = {
            "tool": "tools/convert/repack_qwen35_hybrid.py",
            "axteam_source": ax_path.name,
            "gguf_source": gg_path.name,
            "attn_mode": args.attn_mode,
            "counts": counts,
        }
        w.add_bytes("meta", json.dumps(new_meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, args.force)
    print(f"Published {out} ({out.stat().st_size / (1 << 30):.3f} GiB) in {time.time() - t0:.2f}s")

    if args.verify:
        out_m = mf.ModelFile(str(out))
        for sec in out_m.names():
            assert out_m.verify(sec), f"SHA-256 verification failed on section {sec}"
        print(f"Verified all {len(out_m.names())} sections cleanly.")


if __name__ == "__main__":
    main()
