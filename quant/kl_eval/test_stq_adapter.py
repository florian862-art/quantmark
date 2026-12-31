# SPDX-License-Identifier: Apache-2.0
"""Self-contained CPU tests for STQAdapter (PAIR1 v8 container reader, decoders, qwen4exp mapping, autopsy)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from quant.kl_eval.loaders import (
    STQAdapter,
    STQContainerReader,
    dequant_ggml_rows,
    dequant_pair1_dense_blob,
    dequant_pair1_expert_blob,
    dequant_pair1_inner,
    dequant_pair1_matrix,
    dequant_row_fp8_e4m3fn,
    dequant_row_int8,
    detect_wire_format,
    detect_wire_format_bytes,
    is_stq_checkpoint,
    resolve_adapter,
)
from quant.kl_eval.loaders.stq_adapter import (
    STQ_CONTAINER_EXT,
    STQ_CONTAINER_MAGIC,
    STQ_HEADER_BYTES,
    _FILE_HDR_FMT,
    _KVALUES_IQ4NL,
    _PART_FMT,
    _SECTION_FMT,
    compute_stq_pack_id,
    is_pair1_type,
    pair1_dense_blob_bytes,
    pair1_expert_blob_bytes,
    pair1_trellis_bytes,
    pair1_type_id,
    pair1_type_info,
)


# ---------------------------------------------------------------------------
# Helpers to synthesize valid v2 & v3 STQ container files in tmp_path
# ---------------------------------------------------------------------------


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) // align * align


def _write_v2_container(path: Path, sections: list[tuple[str, bytes]]) -> None:
    cur = STQ_HEADER_BYTES
    entries: list[tuple[str, int, int, bytes, bytes]] = []
    for name, payload in sections:
        off = _align_up(cur, 256)
        digest = hashlib.sha256(payload).digest()
        entries.append((name, off, len(payload), digest, payload))
        cur = off + len(payload)
    total_size = _align_up(cur, 256)
    hdr = bytearray(STQ_HEADER_BYTES)
    struct.pack_into(_FILE_HDR_FMT, hdr, 0, STQ_CONTAINER_MAGIC, 2, len(entries), total_size, 0, 0, b"\x00" * 6, b"\x00" * 32)
    for idx, (name, off, size, digest, _payload) in enumerate(entries):
        struct.pack_into(_SECTION_FMT, hdr, 64 + idx * 128, name.encode("utf-8"), off, size, digest, 0, b"\x00" * 15)
    buf = bytearray(total_size)
    buf[:STQ_HEADER_BYTES] = hdr
    for _name, off, size, _digest, payload in entries:
        buf[off : off + size] = payload
    path.write_bytes(buf)


def _write_v3_two_part_container(
    part1: Path, part1_secs: list[tuple[str, bytes]], part2_secs: list[tuple[str, bytes]]
) -> Path:
    part2 = part1.with_name(part1.name[: -len(f"-01{STQ_CONTAINER_EXT}")] + f"-02{STQ_CONTAINER_EXT}")
    p1_cur, p2_cur = STQ_HEADER_BYTES, STQ_HEADER_BYTES
    all_entries: list[tuple[str, int, int, int, bytes, bytes]] = []
    for name, payload in part1_secs:
        off = _align_up(p1_cur, 256)
        all_entries.append((name, 0, off, len(payload), hashlib.sha256(payload).digest(), payload))
        p1_cur = off + len(payload)
    for name, payload in part2_secs:
        off = _align_up(p2_cur, 256)
        all_entries.append((name, 1, off, len(payload), hashlib.sha256(payload).digest(), payload))
        p2_cur = off + len(payload)
    p1_size = _align_up(p1_cur, 256)
    p2_size = _align_up(p2_cur, 256)
    pack_id = compute_stq_pack_id([(n, pt, o, s, d) for n, pt, o, s, d, _ in all_entries])

    hdr1 = bytearray(STQ_HEADER_BYTES)
    struct.pack_into(_FILE_HDR_FMT, hdr1, 0, STQ_CONTAINER_MAGIC, 3, len(all_entries), p1_size, 0, 1, b"\x00" * 6, pack_id)
    for idx, (name, pt, off, size, digest, _p) in enumerate(all_entries):
        struct.pack_into(_SECTION_FMT, hdr1, 64 + idx * 128, name.encode("utf-8"), off, size, digest, pt, b"\x00" * 15)
    struct.pack_into(_PART_FMT, hdr1, 64 + len(all_entries) * 128, p2_size, pack_id)
    buf1 = bytearray(p1_size)
    buf1[:STQ_HEADER_BYTES] = hdr1
    for _n, pt, off, size, _d, payload in all_entries:
        if pt == 0:
            buf1[off : off + size] = payload
    part1.write_bytes(buf1)

    hdr2 = bytearray(STQ_HEADER_BYTES)
    struct.pack_into(_FILE_HDR_FMT, hdr2, 0, STQ_CONTAINER_MAGIC, 3, 0, p2_size, 1, 1, b"\x00" * 6, pack_id)
    buf2 = bytearray(p2_size)
    buf2[:STQ_HEADER_BYTES] = hdr2
    for _n, pt, off, size, _d, payload in all_entries:
        if pt == 1:
            buf2[off : off + size] = payload
    part2.write_bytes(buf2)
    return part2


def _pack_q8_0(w: np.ndarray) -> bytes:
    """Reference Q8_0 encoder (blocks of 32: f16 d + 32x int8)."""
    rows, cols = w.shape
    blk = w.reshape(rows, cols // 32, 32).astype(np.float32)
    d = (np.max(np.abs(blk), axis=-1) / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)[..., None]
    inv = np.where(d_f32 != 0, 1.0 / d_f32, 0.0)
    qs = np.clip(np.round(blk * inv), -127, 127).astype(np.int8)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, :2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    out[:, :, 2:] = qs.view(np.uint8)
    return out.tobytes()


def _pack_iq4_nl(codes: np.ndarray, scales: np.ndarray) -> bytes:
    """Encode nibble indices [rows, cols//32, 32] in 0..15 + f16 scales [rows, cols//32]."""
    rows, nb, _ = codes.shape
    out = np.empty((rows, nb, 18), dtype=np.uint8)
    out[:, :, :2] = scales.astype(np.float16).view(np.uint8).reshape(rows, nb, 2)
    lo = codes[:, :, :16].astype(np.uint8) & 0x0F
    hi = (codes[:, :, 16:].astype(np.uint8) & 0x0F) << 4
    out[:, :, 2:] = lo | hi
    return out.tobytes()


def _f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    return (u32 >> np.uint32(16)).astype("<u2").tobytes()


def _pack_row_i8(w: np.ndarray) -> tuple[bytes, bytes]:
    amax = np.max(np.abs(w), axis=1)
    sc = np.where(amax > 0, amax / 127.0, 1.0).astype("<f4")
    q = np.clip(np.round(w / sc[:, None]), -127, 127).astype(np.int8)
    return q.tobytes(), sc.tobytes()


# ---------------------------------------------------------------------------
# 1. PAIR1 v8 type registry & reference decoder tests
# ---------------------------------------------------------------------------


def test_all_36_pair1_type_ids_roundtrip() -> None:
    seen = set()
    for tid in range(192, 228):
        assert is_pair1_type(tid)
        info = pair1_type_info(tid)
        assert pair1_type_id(info.rate_n, info.window) == tid
        seen.add((info.rate_n, info.window))
    assert len(seen) == 36
    assert not is_pair1_type(191) and not is_pair1_type(228)
    with pytest.raises(ValueError):
        pair1_type_info(191)
    with pytest.raises(ValueError):
        pair1_type_id(42, window=18)


@pytest.mark.parametrize("type_id", [192, 200, 212, 213, 216, 217, 227])
def test_pair1_dense_and_expert_dequant_f64_vs_f32_parity(type_id: int) -> None:
    rng = np.random.default_rng(type_id)
    info = pair1_type_info(type_id)
    n_out, n_in = 128, 128
    t_bytes = pair1_trellis_bytes(n_out, n_in, info.rate_n)
    trellis = rng.integers(0, 256, size=t_bytes, dtype=np.uint8).tobytes()
    suh = rng.uniform(0.05, 0.25, size=n_in).astype("<f2")
    svh = rng.uniform(0.05, 0.25, size=n_out).astype("<f2")
    blob = trellis + suh.tobytes() + svh.tobytes()
    assert len(blob) == pair1_dense_blob_bytes(n_out, n_in, info.rate_n)

    w64 = dequant_pair1_dense_blob(blob, type_id, n_out, n_in, use_f64=True)
    w32 = dequant_pair1_dense_blob(blob, type_id, n_out, n_in, use_f64=False)
    assert w64.shape == (n_out, n_in) and np.isfinite(w64).all()
    assert np.max(np.abs(w64 - w32)) < 2e-5
    # Inner decode matches direct dequant_pair1_matrix
    w_direct = dequant_pair1_matrix(trellis, suh, svh, type_id, n_out, n_in)
    assert np.array_equal(w64, w_direct)
    assert dequant_pair1_inner(trellis, type_id, n_out, n_in).shape == (n_out, n_in)


def test_pair1_expert_blob_mixed_rates_and_subset_projs() -> None:
    rng = np.random.default_rng(7)
    n_embd, n_ff = 128, 128
    gu_t, up_t, d_t = 213, 196, 227  # Sub-24 gate, W16 up, W18 down
    g_b = rng.integers(0, 256, pair1_trellis_bytes(n_ff, n_embd, pair1_type_info(gu_t).rate_n), dtype=np.uint8).tobytes()
    u_b = rng.integers(0, 256, pair1_trellis_bytes(n_ff, n_embd, pair1_type_info(up_t).rate_n), dtype=np.uint8).tobytes()
    d_b = rng.integers(0, 256, pair1_trellis_bytes(n_embd, n_ff, pair1_type_info(d_t).rate_n), dtype=np.uint8).tobytes()
    vecs = [rng.uniform(0.1, 0.2, n_embd).astype("<f2") for _ in range(6)]
    blob = g_b + u_b + d_b + b"".join(v.tobytes() for v in vecs)
    assert len(blob) == pair1_expert_blob_bytes(n_embd, n_ff, gu_t, d_t, up_t)

    full = dequant_pair1_expert_blob(blob, gu_t, d_t, n_embd, n_ff, up_type=up_t)
    only_d = dequant_pair1_expert_blob(blob, gu_t, d_t, n_embd, n_ff, up_type=up_t, projs=("down",))
    assert set(full) == {"gate", "up", "down"} and set(only_d) == {"down"}
    assert np.array_equal(full["down"], only_d["down"])
    assert np.array_equal(full["gate"], dequant_pair1_matrix(g_b, vecs[0], vecs[1], gu_t, n_ff, n_embd))


# ---------------------------------------------------------------------------
# 2. Companion decoder tests (INT8, FP8 E4M3FN, GGML Q8_0/IQ4_NL/Q5_0/Q4_0)
# ---------------------------------------------------------------------------


def test_companion_int8_and_fp8_e4m3fn_decoders() -> None:
    rng = np.random.default_rng(11)
    w = rng.normal(0.0, 0.5, size=(16, 64)).astype(np.float32)
    q_b, sc_b = _pack_row_i8(w)
    got = dequant_row_int8(q_b, sc_b, 16, 64)
    assert got.shape == (16, 64) and np.max(np.abs(got - w)) < 0.02

    # FP8 E4M3FN spot values: 0x38 = +1.0, 0xB8 = -1.0, 0x7E = +448.0, 0x01 = 2^-9, 0x7F = NaN
    codes = np.array([[0x38, 0xB8, 0x7E, 0x01], [0x00, 0x40, 0xC0, 0x7F]], dtype=np.uint8)
    scales_bf16 = _f32_to_bf16_bytes(np.array([2.0, 0.5], dtype=np.float32))
    out = dequant_row_fp8_e4m3fn(codes.tobytes(), scales_bf16, 2, 4)
    assert np.allclose(out[0], [2.0, -2.0, 896.0, 2.0 * (2.0**-9)], atol=1e-7)
    assert out[1, 0] == 0.0 and out[1, 1] == 1.0 and out[1, 2] == -1.0 and np.isnan(out[1, 3])


def test_ggml_raw_row_decoders() -> None:
    rng = np.random.default_rng(19)
    # Q8_0
    w = rng.normal(0.0, 0.4, size=(4, 64)).astype(np.float32)
    q8 = dequant_ggml_rows(_pack_q8_0(w), 8, 4, 64)
    assert q8.shape == (4, 64) and np.max(np.abs(q8 - w)) < 0.02
    # IQ4_NL exact table check
    codes = rng.integers(0, 16, size=(3, 2, 32), dtype=np.uint8)
    sc = np.array([[0.25, 0.5], [0.125, 1.0], [0.5, 0.25]], dtype=np.float16)
    got_iq4 = dequant_ggml_rows(_pack_iq4_nl(codes, sc), 20, 3, 64)
    ref_iq4 = (_KVALUES_IQ4NL[codes] * sc.astype(np.float32)[..., None]).reshape(3, 64)
    assert np.allclose(got_iq4, ref_iq4, atol=1e-6)
    # F32 / F16 / BF16 passthrough
    assert np.allclose(dequant_ggml_rows(w.astype("<f4").tobytes(), 0, 4, 64), w)
    assert np.allclose(dequant_ggml_rows(w.astype("<f2").tobytes(), 1, 4, 64), w.astype(np.float16).astype(np.float32))
    assert np.allclose(dequant_ggml_rows(_f32_to_bf16_bytes(w), 30, 4, 64), w, atol=1e-2)
    # Q4_0 & Q5_0 synthetic exact blocks
    q4_raw = np.zeros((1, 1, 18), dtype=np.uint8)
    q4_raw[0, 0, :2] = np.array([0.5], dtype="<f2").view(np.uint8)
    q4_raw[0, 0, 2:] = 0xA9  # lo=9 -> +1*0.5=0.5, hi=10 -> +2*0.5=1.0
    got_q4 = dequant_ggml_rows(q4_raw.tobytes(), 2, 1, 32)
    assert np.allclose(got_q4[0, :16], 0.5) and np.allclose(got_q4[0, 16:], 1.0)
    q5_raw = np.zeros((1, 1, 22), dtype=np.uint8)
    q5_raw[0, 0, :2] = np.array([1.0], dtype="<f2").view(np.uint8)
    q5_raw[0, 0, 2:6] = np.array([0xFFFF0000], dtype="<u4").view(np.uint8)  # high bit set on hi 16..31 only
    q5_raw[0, 0, 6:] = 0x10  # lo=0 -> -16, hi=1|16=17 -> +1
    got_q5 = dequant_ggml_rows(q5_raw.tobytes(), 6, 1, 32)
    assert np.allclose(got_q5[0, :16], -16.0) and np.allclose(got_q5[0, 16:], 1.0)


# ---------------------------------------------------------------------------
# 3. Full synthetic tiny qwen4exp container: mapping, GDN unperm, norms, PLE, autopsy
# ---------------------------------------------------------------------------


def _build_tiny_qwen4_pack(pack_path: Path) -> dict[str, np.ndarray]:
    """Synthesize a complete 2-layer qwen4exp v2 pack (L0=GDN, L1=FullAttn+PLE, E=2, H=128, F=128)."""
    rng = np.random.default_rng(42)
    H, F, E, V = 128, 128, 2, 64
    HC_CNT, HC_DIM, HC_RANK = 4, 4 * H, 16
    NK, NV, DV = 2, 4, 32  # v_per_k = 2, Q=64 K=64 V=128 -> qkv_dim=256, z_dim=128
    V_PER_K = NV // NK
    CONV_K = 4
    PLE_ROWS = 256  # 128 shards x 2 rows/shard!
    PLE_DIM = 32
    expected_hf: dict[str, np.ndarray] = {}

    dense_buf = bytearray()
    dense_lines = ["# dense index v3"]
    def add_dense(bname: str, arr: np.ndarray, kind: int) -> None:
        off = _align_up(len(dense_buf), 64)
        dense_buf.extend(b"\x00" * (off - len(dense_buf)))
        if kind == 2:
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif kind == 4:
            raw = _f32_to_bf16_bytes(arr)
        else:
            raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        dense_buf.extend(raw)
        d0 = arr.shape[-1] if arr.ndim >= 1 else 0
        d1 = arr.shape[0] if arr.ndim >= 2 else 0
        dense_lines.append(f"{bname} 0 {kind} {off} {len(raw)} {off} {len(raw)} {d0} {d1} 0 0 1 0 0 0 0 0 0 0")

    d8_buf = bytearray()
    d8_meta: dict[str, Any] = {}
    def add_d8(bname: str, w: np.ndarray) -> np.ndarray:
        n_out, n_in = w.shape
        off = _align_up(len(d8_buf), 256)
        d8_buf.extend(b"\x00" * (off - len(d8_buf)))
        q_b, sc_b = _pack_row_i8(w)
        d8_buf.extend(q_b)
        sc_off = _align_up(len(d8_buf), 256)
        d8_buf.extend(b"\x00" * (sc_off - len(d8_buf)))
        d8_buf.extend(sc_b)
        d8_meta[bname] = {"offset": off, "in": n_in, "out": n_out, "scales_offset": sc_off, "scales_zero": 0}
        return dequant_row_int8(q_b, sc_b, n_out, n_in)

    dstq_buf = bytearray()
    dstq_meta: dict[str, Any] = {}
    def add_dstq(bname: str, n_out: int, n_in: int, tid: int = 227) -> np.ndarray:
        off = _align_up(len(dstq_buf), 256)
        dstq_buf.extend(b"\x00" * (off - len(dstq_buf)))
        info = pair1_type_info(tid)
        tb = rng.integers(0, 256, pair1_trellis_bytes(n_out, n_in, info.rate_n), dtype=np.uint8).tobytes()
        suh = rng.uniform(0.05, 0.15, n_in).astype("<f2")
        svh = rng.uniform(0.05, 0.15, n_out).astype("<f2")
        blob = tb + suh.tobytes() + svh.tobytes()
        dstq_buf.extend(blob)
        dstq_meta[bname] = {"offset": off, "in": n_in, "out": n_out, "type_id": tid, "rate_n": info.rate_n, "window": info.window}
        return dequant_pair1_dense_blob(blob, tid, n_out, n_in)

    hc_buf = bytearray()
    hc_meta: dict[str, Any] = {}
    def add_hc(bname: str, rows: int, cols: int) -> np.ndarray:
        off = _align_up(len(hc_buf), 256)
        hc_buf.extend(b"\x00" * (off - len(hc_buf)))
        codes = rng.choice(np.array([0x38, 0xB8, 0x30, 0xB0, 0x40, 0xC0], dtype=np.uint8), size=(rows, cols))
        hc_buf.extend(codes.tobytes())
        sc_off = _align_up(len(hc_buf), 256)
        hc_buf.extend(b"\x00" * (sc_off - len(hc_buf)))
        sc_b = _f32_to_bf16_bytes(rng.uniform(0.05, 0.25, size=rows).astype(np.float32))
        hc_buf.extend(sc_b)
        hc_meta[bname] = {"rows": rows, "cols": cols, "codes": off, "scales": sc_off}
        return dequant_row_fp8_e4m3fn(codes.tobytes(), sc_b, rows, cols)

    # Permute HF [n_k, v_per_k, head_dim] -> Container [v_per_k, n_k, head_dim]
    def perm_gdn(x: np.ndarray, axis: int, head_dim: int = 1) -> np.ndarray:
        ax = axis % x.ndim
        pre, post = x.shape[:ax], x.shape[ax + 1 :]
        r = x.reshape(*pre, NK, V_PER_K, head_dim, *post)
        p = list(range(r.ndim))
        p[len(pre)], p[len(pre) + 1] = p[len(pre) + 1], p[len(pre)]
        return np.ascontiguousarray(r.transpose(p).reshape(x.shape))

    pfx = "model.language_model"
    # Embeddings & head
    te_w = rng.normal(0.0, 0.2, size=(V, H)).astype(np.float32)
    te_raw = _pack_q8_0(te_w)
    expected_hf[f"{pfx}.embed_tokens.weight"] = dequant_ggml_rows(te_raw, 8, V, H)

    ple_codes = rng.integers(0, 16, size=(PLE_ROWS, PLE_DIM // 32, 32), dtype=np.uint8)
    ple_sc = rng.uniform(0.01, 0.1, size=(PLE_ROWS, PLE_DIM // 32)).astype(np.float16)
    ple_raw = _pack_iq4_nl(ple_codes, ple_sc)
    ple_full = dequant_ggml_rows(ple_raw, 20, PLE_ROWS, PLE_DIM)
    for s_idx in range(128):
        expected_hf[f"{pfx}.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_idx}.weight"] = ple_full[
            s_idx * 2 : (s_idx + 1) * 2
        ]
    gguf_payload = te_raw + ple_raw

    lm_w = rng.normal(0.0, 0.2, size=(V, H)).astype(np.float32)
    lm_q, lm_sc = _pack_row_i8(lm_w)
    head_sc_off = _align_up(len(lm_q), 256)
    head_payload = lm_q + b"\x00" * (head_sc_off - len(lm_q)) + lm_sc
    expected_hf["lm_head.weight"] = dequant_row_int8(lm_q, lm_sc, V, H)

    # Output HC mixer
    ohc_n = rng.normal(0.0, 0.1, size=(HC_DIM,)).astype(np.float32)
    add_dense("output_hc_norm.weight", ohc_n + 1.0, 2)
    expected_hf[f"{pfx}.hyper_connection_mixer.hc_norm.weight"] = ohc_n
    expected_hf[f"{pfx}.hyper_connection_mixer.input_mix_weight_down.weight"] = add_hc("output_hc_down.weight", HC_RANK, HC_DIM)
    expected_hf[f"{pfx}.hyper_connection_mixer.input_mix_weight_up.weight"] = add_hc("output_hc_up.weight", HC_DIM, HC_RANK)

    # Layers 0 (GDN) and 1 (Full Attn + PLE)
    experts_buf = bytearray()
    layout_lines = [f"# experts v8 (n_expert {E})"]
    for layer in range(2):
        lp = f"{pfx}.layers.{layer}"
        bp = f"blk.{layer}"
        for hc_hf, hc_b in (("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")):
            hn = rng.normal(0.0, 0.1, size=(HC_DIM,)).astype(np.float32)
            add_dense(f"{bp}.{hc_b}_norm.weight", hn + 1.0, 2)
            expected_hf[f"{lp}.{hc_hf}.hc_norm.weight"] = hn
            hi = rng.normal(0.0, 0.1, size=(HC_CNT, HC_DIM)).astype(np.float32)
            add_dense(f"{bp}.{hc_b}_inject.weight", hi, 4)
            expected_hf[f"{lp}.{hc_hf}.block_inject_weight.weight"] = hi
            expected_hf[f"{lp}.{hc_hf}.input_mix_weight_down.weight"] = add_hc(f"{bp}.{hc_b}_down.weight", HC_RANK, HC_DIM)
            expected_hf[f"{lp}.{hc_hf}.input_mix_weight_up.weight"] = add_hc(f"{bp}.{hc_b}_up.weight", HC_DIM, HC_RANK)

        if layer == 0:  # GDN
            a_log = rng.uniform(-2.0, 2.0, size=(NV,)).astype(np.float32)
            add_dense(f"{bp}.ssm_a", -np.exp(perm_gdn(a_log, 0)), 2)
            expected_hf[f"{lp}.linear_attn.A_log"] = a_log

            dt_b = rng.normal(0.0, 0.5, size=(NV,)).astype(np.float32)
            add_dense(f"{bp}.ssm_dt.bias", perm_gdn(dt_b, 0), 2)
            expected_hf[f"{lp}.linear_attn.dt_bias"] = dt_b

            sn = rng.uniform(0.5, 1.5, size=(DV,)).astype(np.float32)
            add_dense(f"{bp}.ssm_norm.weight", sn, 2)  # RAW (no +1.0!)
            expected_hf[f"{lp}.linear_attn.norm.weight"] = sn

            cv = rng.normal(0.0, 0.2, size=(2 * NK * DV + NV * DV, 1, CONV_K)).astype(np.float32)
            cv_b = cv.copy()
            cv_b[2 * NK * DV :] = perm_gdn(cv_b[2 * NK * DV :], 0, head_dim=DV)
            add_dense(f"{bp}.ssm_conv1d.weight", cv_b.reshape(-1, CONV_K), 2)
            expected_hf[f"{lp}.linear_attn.conv1d.weight"] = cv

            ia = rng.normal(0.0, 0.1, size=(NV, H)).astype(np.float32)
            add_dense(f"{bp}.ssm_alpha.weight", perm_gdn(ia, 0), 4)
            expected_hf[f"{lp}.linear_attn.in_proj_a.weight"] = ia
            ib = rng.normal(0.0, 0.1, size=(NV, H)).astype(np.float32)
            add_dense(f"{bp}.ssm_beta.weight", perm_gdn(ib, 0), 4)
            expected_hf[f"{lp}.linear_attn.in_proj_b.weight"] = ib

            # attn_qkv & attn_gate in dense_stq (all_outputs layout); ssm_out in dense_i8
            qkv_raw = add_dstq(f"{bp}.attn_qkv.weight", 2 * NK * DV + NV * DV, H, tid=227)
            qkv_exp = qkv_raw.copy()
            qkv_exp[2 * NK * DV :] = qkv_exp[2 * NK * DV :].reshape(V_PER_K, NK, DV, H).transpose(1, 0, 2, 3).reshape(NV * DV, H)
            expected_hf[f"{lp}.linear_attn.in_proj_qkv.weight"] = qkv_exp

            z_raw = add_dstq(f"{bp}.attn_gate.weight", NV * DV, H, tid=217)
            expected_hf[f"{lp}.linear_attn.in_proj_z.weight"] = z_raw.reshape(V_PER_K, NK, DV, H).transpose(1, 0, 2, 3).reshape(NV * DV, H)

            so_w = rng.normal(0.0, 0.2, size=(H, NV * DV)).astype(np.float32)
            so_q = add_d8(f"{bp}.ssm_out.weight", perm_gdn(so_w, 1, head_dim=DV))
            expected_hf[f"{lp}.linear_attn.out_proj.weight"] = so_q.reshape(H, V_PER_K, NK, DV).transpose(0, 2, 1, 3).reshape(H, NV * DV)
        else:  # Full Attention + PLE
            expected_hf[f"{lp}.self_attn.q_proj.weight"] = add_dstq(f"{bp}.attn_q.weight", 2 * H, H, tid=227)
            expected_hf[f"{lp}.self_attn.k_proj.weight"] = add_d8(f"{bp}.attn_k.weight", rng.normal(0.0, 0.2, (H, H)).astype(np.float32))
            expected_hf[f"{lp}.self_attn.v_proj.weight"] = add_d8(f"{bp}.attn_v.weight", rng.normal(0.0, 0.2, (H, H)).astype(np.float32))
            expected_hf[f"{lp}.self_attn.o_proj.weight"] = add_d8(f"{bp}.attn_output.weight", rng.normal(0.0, 0.2, (H, H)).astype(np.float32))
            qn = rng.normal(0.0, 0.1, (64,)).astype(np.float32)
            kn = rng.normal(0.0, 0.1, (64,)).astype(np.float32)
            iqn = rng.normal(0.0, 0.1, (32,)).astype(np.float32)
            ikn = rng.normal(0.0, 0.1, (32,)).astype(np.float32)
            add_dense(f"{bp}.attn_q_norm.weight", qn + 1.0, 2)
            add_dense(f"{bp}.attn_k_norm.weight", kn + 1.0, 2)
            add_dense(f"{bp}.indexer.q_norm.weight", iqn + 1.0, 2)
            add_dense(f"{bp}.indexer.k_norm.weight", ikn + 1.0, 2)
            expected_hf[f"{lp}.self_attn.q_norm.weight"] = qn
            expected_hf[f"{lp}.self_attn.k_norm.weight"] = kn
            expected_hf[f"{lp}.self_attn.indexer.q_layernorm.weight"] = iqn
            expected_hf[f"{lp}.self_attn.indexer.k_layernorm.weight"] = ikn
            iq = add_d8(f"{bp}.indexer.q_proj.weight", rng.normal(0.0, 0.2, (64, H)).astype(np.float32))
            ik = add_d8(f"{bp}.indexer.k_proj.weight", rng.normal(0.0, 0.2, (32, H)).astype(np.float32))
            expected_hf[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = np.concatenate([iq, ik], axis=0)

            # PLE layer weights
            pcv = rng.normal(0.0, 0.1, (HC_DIM, 1, CONV_K)).astype(np.float32)
            pk = rng.normal(0.0, 0.1, (HC_DIM, H)).astype(np.float32)
            pv = rng.normal(0.0, 0.1, (H, H)).astype(np.float32)
            pnc = rng.normal(0.0, 0.1, (HC_DIM,)).astype(np.float32)
            pnk = rng.normal(0.0, 0.1, (HC_DIM,)).astype(np.float32)
            pnq = rng.normal(0.0, 0.1, (HC_DIM,)).astype(np.float32)
            add_dense(f"{bp}.ple_conv1d.weight", pcv.reshape(HC_DIM, CONV_K), 5)
            add_dense(f"{bp}.ple_key.weight", pk, 4)
            add_dense(f"{bp}.ple_value.weight", pv, 4)
            add_dense(f"{bp}.ple_norm_conv.weight", pnc + 1.0, 2)
            add_dense(f"{bp}.ple_norm_key.weight", pnk + 1.0, 2)
            add_dense(f"{bp}.ple_norm_query.weight", pnq + 1.0, 2)
            expected_hf[f"{lp}.ple.conv1d.weight"] = pcv
            expected_hf[f"{lp}.ple.key_proj.weight"] = pk
            expected_hf[f"{lp}.ple.value_proj.weight"] = pv
            expected_hf[f"{lp}.ple.norm_conv.weight"] = pnc
            expected_hf[f"{lp}.ple.norm_key.weight"] = pnk
            expected_hf[f"{lp}.ple.norm_query.weight"] = pnq
            expected_hf[f"{lp}.ple.ple_embedding.layer_multipliers"] = np.array([11, 22, 33], dtype=np.int64)
            expected_hf[f"{lp}.ple.ple_embedding.ngram_heads_offsets"] = np.array([0, 128], dtype=np.int64)
            expected_hf[f"{lp}.ple.ple_embedding.ngram_heads_vocab_sizes"] = np.array([128, 128], dtype=np.int64)

        # Router + shared expert
        rg = rng.normal(0.0, 0.1, (E, H)).astype(np.float32)
        rsg = rng.normal(0.0, 0.1, (1, H)).astype(np.float32)
        add_dense(f"{bp}.ffn_gate_inp.weight", rg, 4)
        add_dense(f"{bp}.ffn_gate_inp_shexp.weight", rsg, 4)
        expected_hf[f"{lp}.mlp.gate.weight"] = rg
        expected_hf[f"{lp}.mlp.shared_expert_gate.weight"] = rsg
        expected_hf[f"{lp}.mlp.shared_expert.gate_proj.weight"] = add_d8(f"{bp}.ffn_gate_shexp.weight", rng.normal(0.0, 0.2, (F, H)).astype(np.float32))
        expected_hf[f"{lp}.mlp.shared_expert.up_proj.weight"] = add_d8(f"{bp}.ffn_up_shexp.weight", rng.normal(0.0, 0.2, (F, H)).astype(np.float32))
        expected_hf[f"{lp}.mlp.shared_expert.down_proj.weight"] = add_d8(f"{bp}.ffn_down_shexp.weight", rng.normal(0.0, 0.2, (H, F)).astype(np.float32))

        # MoE PAIR1 experts (mixed W16 + W18!)
        layer_off = len(experts_buf)
        gu_arr = np.empty((E, 2 * F, H), dtype=np.float32)
        dn_arr = np.empty((E, H, F), dtype=np.float32)
        e_blobs = []
        e_meta = []
        for ex in range(E):
            gt = 196 if ex == 0 else 217
            dt = 200 if ex == 0 else 219
            ut = gt
            gb = rng.integers(0, 256, pair1_trellis_bytes(F, H, pair1_type_info(gt).rate_n), dtype=np.uint8).tobytes()
            ub = rng.integers(0, 256, pair1_trellis_bytes(F, H, pair1_type_info(ut).rate_n), dtype=np.uint8).tobytes()
            db = rng.integers(0, 256, pair1_trellis_bytes(H, F, pair1_type_info(dt).rate_n), dtype=np.uint8).tobytes()
            vecs = b"".join(rng.uniform(0.05, 0.15, H).astype("<f2").tobytes() for _ in range(6))
            blob = gb + ub + db + vecs
            mats = dequant_pair1_expert_blob(blob, gt, dt, H, F, up_type=ut)
            gu_arr[ex, :F] = mats["gate"]
            gu_arr[ex, F:] = mats["up"]
            dn_arr[ex] = mats["down"]
            e_blobs.append(blob)
            e_meta.append((gt, dt, ut, len(blob)))
        max_blob = max(m[3] for m in e_meta)
        layout_lines.append(f"{layer} {e_meta[0][0]} {e_meta[0][1]} {layer_off} {max_blob} {e_meta[0][2]}")
        for ex, ((gt, dt, ut, blen), blob) in enumerate(zip(e_meta, e_blobs)):
            layout_lines.append(f"e {layer} {ex} {gt} {dt} {ut} {blen}")
            experts_buf.extend(blob)
        expected_hf[f"{lp}.mlp.experts.gate_up_proj"] = gu_arr
        expected_hf[f"{lp}.mlp.experts.down_proj"] = dn_arr

    dense_lines.insert(1, f"# align 64 pool {len(dense_buf)} tensors {len(dense_lines) - 1}")
    meta = {
        "version": 2,
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": 2,
            "qwen4exp.embedding_length": H,
            "qwen4exp.expert_feed_forward_length": F,
            "qwen4exp.expert_count": E,
            "qwen4exp.hyper_connection.count": HC_CNT,
            "qwen4exp.attention.recurrent_layers": [True, False],
            "qwen4exp.attention.key_length": 64,
            "qwen4exp.attention.indexer.key_length": 32,
            "qwen4exp.ssm.group_count": NK,
            "qwen4exp.ssm.time_step_rank": NV,
            "qwen4exp.ssm.state_size": DV,
            "qwen4exp.ssm.conv_kernel": CONV_K,
            "qwen4exp.ple.layers": [1],
            "qwen4exp.ple.conv_kernel": CONV_K,
            "qwen4exp.ple.layer_multipliers": [11, 22, 33],
            "qwen4exp.ple.head_offsets": [0, 128],
            "qwen4exp.ple.head_vocab_sizes": [128, 128],
        },
        "tensors": {
            "token_embd.weight": {"type": "Q8_0", "type_id": 8, "shape": [H, V], "bytes": len(te_raw), "offset": 0},
            "per_layer_token_embd.weight": {"type": "IQ4_NL", "type_id": 20, "shape": [PLE_DIM, PLE_ROWS], "bytes": len(ple_raw), "offset": len(te_raw)},
        },
        "head_i8": {"section": "head_i8", "in": H, "out": V, "scales_offset": head_sc_off},
        "dense_i8": {"section": "dense_i8", "tensors": d8_meta},
        "dense_stq": {"section": "dense_stq", "tensors": dstq_meta},
        "hc_fp8": {"section": "hc_fp8", "tensors": hc_meta},
    }
    _write_v2_container(
        pack_path,
        [
            ("dense", bytes(dense_buf)),
            ("dense.index", ("\n".join(dense_lines) + "\n").encode("utf-8")),
            ("gguf", gguf_payload),
            ("head_i8", head_payload),
            ("dense_i8", bytes(d8_buf)),
            ("dense_stq", bytes(dstq_buf)),
            ("hc_fp8", bytes(hc_buf)),
            ("experts.layout", ("\n".join(layout_lines) + "\n").encode("utf-8")),
            ("experts", bytes(experts_buf)),
            ("dflash2", b"\x00" * 4096),
            ("vision/mmproj", b"\x00" * 8192),
            ("meta", json.dumps(meta).encode("utf-8")),
        ],
    )
    return expected_hf


def test_tiny_qwen4_stq_end_to_end_mapping_and_autopsy(tmp_path: Path) -> None:
    pack = tmp_path / f"tiny-qwen4-stq{STQ_CONTAINER_EXT}"
    expected = _build_tiny_qwen4_pack(pack)

    assert is_stq_checkpoint(pack)
    assert is_stq_checkpoint(tmp_path)
    assert detect_wire_format_bytes(STQ_CONTAINER_MAGIC + b"\x00" * 16) == "stq"
    probe = detect_wire_format(pack)
    assert probe["wire_format"] == "stq" and probe["recommended_adapter"] == "stq"

    with resolve_adapter(pack) as ad:
        assert isinstance(ad, STQAdapter) and ad.format_name == "stq"
        assert set(ad.list_tensors()) == set(expected.keys())
        for name, ref in expected.items():
            got = ad.load_tensor(name, device="cpu", dtype=torch.float32)
            if ref.dtype == np.int64:
                assert got.dtype == torch.int64 and np.array_equal(got.numpy(), ref), name
            else:
                assert got.dtype == torch.float32 and tuple(got.shape) == tuple(ref.shape), name
                tol = 1e-2 if (name.endswith(("inject_weight.weight", "in_proj_a.weight", "in_proj_b.weight", "ple.key_proj.weight", "ple.value_proj.weight", "ple.conv1d.weight", "mlp.gate.weight", "shared_expert_gate.weight"))) else 1e-4
                assert np.max(np.abs(got.numpy() - ref)) < tol, f"Mismatch on {name}"

        # Confirm int64 buffers stay int64 even when bf16 is requested (like exact_runner does)
        buf_t = ad.load_tensor("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", dtype=torch.bfloat16)
        assert buf_t.dtype == torch.int64

        rep = ad.autopsy()
        conserved = (
            rep["gpu_vram_bytes"]
            + rep["ram_offload_bytes"]
            + rep["mtp_excluded_bytes"]
            + rep["visual_excluded_bytes"]
            + rep["container_overhead_bytes"]
        )
        assert conserved == rep["disk_bytes"]
        assert rep["mtp_excluded_bytes"] == 4096
        assert rep["visual_excluded_bytes"] == 8192
        assert rep["offload_note"] == "IQ4_NL PLE table resident in host RAM"
        assert rep["routed_bpw"] > 1.0
        assert rep["quant_component_map"]["dense_stq_count"] == 3


def test_unfused_moe_mode_matches_fused(tmp_path: Path) -> None:
    pack = tmp_path / f"tiny-unfused{STQ_CONTAINER_EXT}"
    expected = _build_tiny_qwen4_pack(pack)
    with STQAdapter(pack, fuse_moe_experts=False) as ad:
        g0 = ad.load_tensor("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", dtype=torch.float32).numpy()
        u0 = ad.load_tensor("model.language_model.layers.0.mlp.experts.0.up_proj.weight", dtype=torch.float32).numpy()
        d0 = ad.load_tensor("model.language_model.layers.0.mlp.experts.0.down_proj.weight", dtype=torch.float32).numpy()
        ref_gu = expected["model.language_model.layers.0.mlp.experts.gate_up_proj"][0]
        ref_dn = expected["model.language_model.layers.0.mlp.experts.down_proj"][0]
        assert np.allclose(np.concatenate([g0, u0], axis=0), ref_gu, atol=1e-5)
        assert np.allclose(d0, ref_dn, atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Multi-part v3 pack & fail-closed security tests
# ---------------------------------------------------------------------------


def test_multipart_v3_pack_and_checksum_failure(tmp_path: Path) -> None:
    p1 = tmp_path / f"multi-01{STQ_CONTAINER_EXT}"
    meta = json.dumps({"version": 3, "gguf_kv": {"general.architecture": "generic"}}).encode("utf-8")
    p2 = _write_v3_two_part_container(p1, [("meta", meta)], [("payload", b"hello-part-2")])

    r = STQContainerReader(p1)
    assert r.version == 3 and len(r.part_paths) == 2
    assert r.read_section("payload") == b"hello-part-2"
    r.close()

    # Corrupt pack_id in part 2 -> fail closed
    raw2 = bytearray(p2.read_bytes())
    raw2[32] ^= 0xFF
    p2.write_bytes(raw2)
    with pytest.raises(ValueError, match="pack_id"):
        STQContainerReader(p1)


def test_resolve_adapter_rejects_tcq_shapes_and_outside_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    real_pack = outside / f"ext{STQ_CONTAINER_EXT}"
    _build_tiny_qwen4_pack(real_pack)

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    link = ckpt_dir / f"model{STQ_CONTAINER_EXT}"
    os.symlink(real_pack, link)

    assert not is_stq_checkpoint(ckpt_dir)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        resolve_adapter(ckpt_dir)
    with pytest.raises(ValueError, match="escapes checkpoint root"):
        STQAdapter(ckpt_dir)

    with pytest.raises(ValueError, match="tcq_shapes"):
        resolve_adapter(real_pack, tcq_shapes={"foo": (8, 8)})


def test_hf_cache_snapshot_symlinks_accepted_for_v2_and_v3(tmp_path: Path) -> None:
    repo = tmp_path / "models--org--stq-model"
    snap = repo / "snapshots" / "0123456789abcdef"
    blobs = repo / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir()

    # Single-file v2 pack via HF snapshot symlink
    blob_v2 = blobs / "blob_v2"
    _build_tiny_qwen4_pack(blob_v2)
    link_v2 = snap / f"model-v2{STQ_CONTAINER_EXT}"
    os.symlink(os.path.relpath(blob_v2, snap), link_v2)
    assert is_stq_checkpoint(snap)
    ad = resolve_adapter(snap)
    assert isinstance(ad, STQAdapter)
    assert len(ad.list_tensors()) > 100
    ad.close()

    # Multi-part v3 pack via HF snapshot symlinks
    tmp_build = tmp_path / "v3_src"
    tmp_build.mkdir()
    src_p1 = tmp_build / f"split-01{STQ_CONTAINER_EXT}"
    meta = json.dumps({"version": 3, "gguf_kv": {"general.architecture": "generic"}}).encode("utf-8")
    src_p2 = _write_v3_two_part_container(src_p1, [("meta", meta)], [("payload", b"hf-cache-part-2")])
    b1, b2 = blobs / "v3_part1", blobs / "v3_part2"
    b1.write_bytes(src_p1.read_bytes())
    b2.write_bytes(src_p2.read_bytes())
    snap_v3 = repo / "snapshots" / "fedcba9876543210"
    snap_v3.mkdir(parents=True)
    l1 = snap_v3 / f"split-01{STQ_CONTAINER_EXT}"
    l2 = snap_v3 / f"split-02{STQ_CONTAINER_EXT}"
    os.symlink(os.path.relpath(b1, snap_v3), l1)
    os.symlink(os.path.relpath(b2, snap_v3), l2)
    r = STQContainerReader(l1)
    assert r.version == 3 and r.read_section("payload") == b"hf-cache-part-2"
    r.close()


def test_exact_runner_materializes_stq_adapter_into_meta_skeleton(tmp_path: Path) -> None:
    """Exercise `_materialize_utq_adapter_into_skeleton` end-to-end on a meta-device Qwen4 skeleton."""
    from quant.kl_eval import exact_runner as er

    pack_path = tmp_path / f"tiny_q4{STQ_CONTAINER_EXT}"
    expected = _build_tiny_qwen4_pack(pack_path)

    # Build a meta-device Module mirroring the exact Qwen4 HF skeleton keys (with consolidated ngram_embedding.weight
    # to also test sharded PLE reassembly and I64 buffer preservation!).
    class _DynModule(torch.nn.Module):
        pass

    def _register_nested(root: torch.nn.Module, full_key: str, tensor: torch.Tensor, *, is_buf: bool) -> None:
        parts = full_key.split(".")
        cur = root
        for part in parts[:-1]:
            if not hasattr(cur, part):
                setattr(cur, part, _DynModule())
            cur = getattr(cur, part)
        if is_buf:
            cur.register_buffer(parts[-1], tensor, persistent=True)
        else:
            cur.register_parameter(parts[-1], torch.nn.Parameter(tensor, requires_grad=False))

    ple_shard_rx = re.compile(r"^(?P<stem>.+)\.shard_(?P<idx>\d+)\.weight$")
    with torch.device("meta"):
        skel = _DynModule()
        ple_stems: dict[str, tuple[int, int]] = {}
        for k, arr in expected.items():
            m = ple_shard_rx.match(k)
            if m is not None:
                stem = m.group("stem")
                rows, cols = ple_stems.get(stem, (0, int(arr.shape[1])))
                ple_stems[stem] = (rows + int(arr.shape[0]), cols)
                continue
            if arr.dtype == np.int64:
                _register_nested(skel, k, torch.empty(arr.shape, dtype=torch.int64, device="meta"), is_buf=True)
            else:
                _register_nested(skel, k, torch.empty(arr.shape, dtype=torch.bfloat16, device="meta"), is_buf=False)
        for stem, (rows, cols) in ple_stems.items():
            _register_nested(
                skel, f"{stem}.weight", torch.empty((rows, cols), dtype=torch.bfloat16, device="meta"), is_buf=False
            )

    ad = STQAdapter(pack_path, fuse_moe_experts=True)
    try:
        er._materialize_utq_adapter_into_skeleton(
            skel,
            ad,
            dtype=torch.bfloat16,
            device_map=None,
            default_device=torch.device("cpu"),
            decoder_only=True,
        )
    finally:
        ad.close()

    sd = skel.state_dict()
    assert all(t.device.type == "cpu" for t in sd.values())
    # Verify I64 PLE buffers kept exact int64 dtype and values
    for suf in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        bk = f"model.language_model.layers.1.ple.ple_embedding.{suf}"
        assert sd[bk].dtype == torch.int64
        assert np.array_equal(sd[bk].numpy(), expected[bk])
    # Verify sharded PLE reassembled cleanly into single [256, 32] weight
    ple_k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    ref_ple = np.concatenate(
        [
            expected[f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"]
            for i in range(128)
        ],
        axis=0,
    )
    assert sd[ple_k].shape == ref_ple.shape
    ref_ple_bf16 = torch.from_numpy(ref_ple).to(torch.bfloat16).float().numpy()
    assert np.array_equal(sd[ple_k].float().numpy(), ref_ple_bf16)
    # Verify lm_head & GDN out_proj & fused MoE materialized cleanly
    assert np.allclose(
        sd["lm_head.weight"].float().numpy(), expected["lm_head.weight"], atol=3e-2
    )
    assert np.allclose(
        sd["model.language_model.layers.0.linear_attn.out_proj.weight"].float().numpy(),
        expected["model.language_model.layers.0.linear_attn.out_proj.weight"],
        atol=5e-2,
    )


def test_resolve_hf_multipart_v3_downloads_all_sibling_parts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `resolve_local_or_hf_quant_artifact(..., fmt='stq')` fetches part 02..N for v3 packs."""
    from quant.kl_eval import exact_runner as er
    import huggingface_hub

    src_dir = tmp_path / "hf_remote"
    src_dir.mkdir()
    p1 = src_dir / f"pack-01{STQ_CONTAINER_EXT}"
    meta = json.dumps({"version": 3, "gguf_kv": {"general.architecture": "generic"}}).encode("utf-8")
    p2 = _write_v3_two_part_container(p1, [("meta", meta)], [("payload", b"part2-ok")])

    dl_dir = tmp_path / "hf_cache"
    dl_dir.mkdir()
    downloaded: list[str] = []

    def _fake_dl(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append(filename)
        dst = dl_dir / filename
        dst.write_bytes((src_dir / filename).read_bytes())
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    got = er.resolve_local_or_hf_quant_artifact(
        quant="org/repo-stq",
        fmt="stq",
        commit_sha="a" * 40,
        quant_file=p1.name,
    )
    assert downloaded == [p1.name, p2.name]
    with STQContainerReader(got) as r:
        assert r.version == 3 and r.read_section("payload") == b"part2-ok"


def test_sparse_experts_layout_and_dense_index_fail_closed() -> None:
    from quant.kl_eval.loaders.stq_adapter import parse_dense_index_text, parse_experts_layout_text

    # Dense-prefix architecture (e.g. DeepSeek-style: layers 0..2 dense, MoE starts at layer 3)
    lay_txt = "# experts v8 (n_expert 2)\n3 196 196 0 100 196\ne 3 0 196 196 196 100\ne 3 1 196 196 196 100\n"
    el = parse_experts_layout_text(lay_txt)
    assert el.n_layers == 4 and el.n_experts == 2 and el.total_bytes == 200
    assert (3, 0) in el.experts and (3, 1) in el.experts and (0, 0) not in el.experts

    # Malformed / duplicate dense.index lines must fail closed
    with pytest.raises(ValueError, match="Malformed dense.index"):
        parse_dense_index_text("# dense index v3\nbad_line 1 2 3\n")
    good_line = "blk.0.norm.weight 2 2 0 16 0 16 4 0 0 0\n"
    with pytest.raises(ValueError, match="Duplicate dense.index"):
        parse_dense_index_text("# dense index v3\n" + good_line + good_line)


def test_autopsy_rejects_mutated_metadata_bytes_and_gguf_overlap(tmp_path: Path) -> None:
    """P1 regression: mutating meta['tensors'][*]['bytes'] or overlapping gguf spans must fail closed."""
    base_pack = tmp_path / f"base{STQ_CONTAINER_EXT}"
    _build_tiny_qwen4_pack(base_pack)

    with STQAdapter(base_pack) as ad_ok:
        ref_autopsy = dict(ad_ok.autopsy())
        raw_sections = [
            (name, ad_ok.reader.read_slice(name, 0, ad_ok.reader.sections[name].size))
            for name in ad_ok.reader.section_order
        ]
        base_meta = json.loads(ad_ok.reader.read_section("meta").decode("utf-8"))

    def _rebuild(path: Path, new_meta: dict) -> None:
        secs = [
            (n, json.dumps(new_meta).encode("utf-8") if n == "meta" else b)
            for n, b in raw_sections
        ]
        _write_v2_container(path, secs)

    # 1. Zero out declared bytes while keeping weights & valid container section digests identical
    meta_zero = json.loads(json.dumps(base_meta))
    meta_zero["tensors"]["token_embd.weight"]["bytes"] = 0
    meta_zero["tensors"]["per_layer_token_embd.weight"]["bytes"] = 0
    mut_zero = tmp_path / f"mut_zero{STQ_CONTAINER_EXT}"
    _rebuild(mut_zero, meta_zero)
    with pytest.raises(ValueError, match="declared bytes"):
        STQAdapter(mut_zero)

    # 2. Overlapping GGML tensor ranges inside the gguf section must fail closed
    meta_ov = json.loads(json.dumps(base_meta))
    meta_ov["tensors"]["per_layer_token_embd.weight"]["offset"] = 0
    mut_ov = tmp_path / f"mut_ov{STQ_CONTAINER_EXT}"
    _rebuild(mut_ov, meta_ov)
    with pytest.raises(ValueError, match="Overlapping GGML tensors"):
        STQAdapter(mut_ov)

    # 3. Omitting optional 'bytes' still derives exact geometry bytes and matches reference autopsy
    meta_nobytes = json.loads(json.dumps(base_meta))
    del meta_nobytes["tensors"]["token_embd.weight"]["bytes"]
    del meta_nobytes["tensors"]["per_layer_token_embd.weight"]["bytes"]
    clean_nobytes = tmp_path / f"clean_nobytes{STQ_CONTAINER_EXT}"
    _rebuild(clean_nobytes, meta_nobytes)
    with STQAdapter(clean_nobytes) as ad_nb:
        rep = ad_nb.autopsy()
        assert rep["gpu_vram_bytes"] == ref_autopsy["gpu_vram_bytes"]
        assert rep["ram_offload_bytes"] == ref_autopsy["ram_offload_bytes"]
        assert rep["effective_bpw"] == pytest.approx(ref_autopsy["effective_bpw"], rel=0, abs=1e-9)


def test_metadata_section_stale_sha256_fails_closed(tmp_path: Path) -> None:
    """P1 regression: mutating meta, dense.index, or experts.layout in-place with stale digests must fail closed."""
    # 1. v3 container with in-place mutated meta payload keeping old digest & pack_id
    p1 = tmp_path / f"stale-meta-01{STQ_CONTAINER_EXT}"
    meta_bytes = b'{"x":1}'
    _write_v3_two_part_container(p1, [("meta", meta_bytes)], [("payload", b"ok")])
    raw = bytearray(p1.read_bytes())
    pos = raw.index(meta_bytes, STQ_HEADER_BYTES)
    raw[pos : pos + len(meta_bytes)] = b'{"x":2}'
    p1.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        STQContainerReader(p1)

    # 2. v2 container with in-place mutated dense.index payload
    di_pack = tmp_path / f"stale-di{STQ_CONTAINER_EXT}"
    di_bytes = b"# dense index v3\nblk.0.norm.weight 2 2 0 16 0 16 4 0 0 0\n"
    _write_v2_container(di_pack, [("meta", b"{}"), ("dense.index", di_bytes)])
    raw_di = bytearray(di_pack.read_bytes())
    pos_di = raw_di.index(b"blk.0.norm.weight", STQ_HEADER_BYTES)
    raw_di[pos_di + 4 : pos_di + 5] = b"9"
    di_pack.write_bytes(bytes(raw_di))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        STQContainerReader(di_pack)

    # 3. v2 container with in-place mutated experts.layout payload
    el_pack = tmp_path / f"stale-el{STQ_CONTAINER_EXT}"
    el_bytes = b"# experts v8 (n_expert 1)\n0 196 196 0 100 196\ne 0 0 196 196 196 100\n"
    _write_v2_container(el_pack, [("meta", b"{}"), ("experts.layout", el_bytes)])
    raw_el = bytearray(el_pack.read_bytes())
    pos_el = raw_el.index(b"196 196", STQ_HEADER_BYTES)
    raw_el[pos_el + 2 : pos_el + 3] = b"8"
    el_pack.write_bytes(bytes(raw_el))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        STQContainerReader(el_pack)


def test_resolve_hf_stq_preflight_traversal_cap_and_nested_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2 regression: reject traversal, short headers, and extra_parts > 64 before sibling fetches; allow nested paths."""
    from quant.kl_eval import exact_runner as er
    from quant.kl_eval.loaders.stq_adapter import STQ_MAX_EXTRA_PARTS
    import huggingface_hub

    downloaded: list[str] = []

    def _fail_if_called(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append(filename)
        raise AssertionError(f"Should not download unsafe quant_file={filename!r}")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail_if_called)
    for bad in (
        f"../evil{STQ_CONTAINER_EXT}",
        f"a/../../evil{STQ_CONTAINER_EXT}",
        f"/abs/pack{STQ_CONTAINER_EXT}",
        f"sub\\pack{STQ_CONTAINER_EXT}",
        f"pack\x00{STQ_CONTAINER_EXT}",
        f"C:pack{STQ_CONTAINER_EXT}",
    ):
        with pytest.raises(ValueError, match="Unsafe|Invalid"):
            er.resolve_local_or_hf_quant_artifact(
                quant="org/repo-stq", fmt="stq", commit_sha="a" * 40, quant_file=bad
            )
    assert downloaded == []

    # Short 64-byte mock header declaring 65 extra parts -> fails closed with 0 sibling fetches
    short_hdr = struct.pack("<8sIIQBB6s32s", STQ_CONTAINER_MAGIC, 3, 0, 64, 0, STQ_MAX_EXTRA_PARTS + 1, b"\x00" * 6, b"\x11" * 32)
    short_file = tmp_path / f"short-01{STQ_CONTAINER_EXT}"
    short_file.write_bytes(short_hdr)
    downloaded.clear()

    def _dl_short(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append(filename)
        return str(short_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _dl_short)
    with pytest.raises(ValueError, match="smaller than"):
        er.resolve_local_or_hf_quant_artifact(
            quant="org/repo-stq", fmt="stq", commit_sha="a" * 40, quant_file=short_file.name
        )
    assert downloaded == [short_file.name]

    # Full 64 KiB header declaring extra_parts=65 > STQ_MAX_EXTRA_PARTS -> fails closed in both resolver & reader (0 siblings)
    cap_hdr = bytearray(STQ_HEADER_BYTES)
    struct.pack_into(
        "<8sIIQBB6s32s",
        cap_hdr,
        0,
        STQ_CONTAINER_MAGIC,
        3,
        0,
        STQ_HEADER_BYTES,
        0,
        STQ_MAX_EXTRA_PARTS + 1,
        b"\x00" * 6,
        b"\x22" * 32,
    )
    cap_file = tmp_path / f"cap-01{STQ_CONTAINER_EXT}"
    cap_file.write_bytes(bytes(cap_hdr))
    downloaded.clear()

    def _dl_cap(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append(filename)
        return str(cap_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _dl_cap)
    with pytest.raises(ValueError, match="exceeds maximum"):
        er.resolve_local_or_hf_quant_artifact(
            quant="org/repo-stq", fmt="stq", commit_sha="a" * 40, quant_file=cap_file.name
        )
    assert downloaded == [cap_file.name]
    with pytest.raises(ValueError, match="exceeds maximum"):
        STQContainerReader(cap_file)

    # Nested safe relative path ("nested/tier/pack-01<ext>") downloads both parts cleanly
    src_nested = tmp_path / "remote" / "nested" / "tier"
    src_nested.mkdir(parents=True)
    p1 = src_nested / f"pack-01{STQ_CONTAINER_EXT}"
    meta = json.dumps({"version": 3, "gguf_kv": {"general.architecture": "generic"}}).encode("utf-8")
    _write_v3_two_part_container(p1, [("meta", meta)], [("payload", b"nested-ok")])

    dl_root = tmp_path / "cache"
    downloaded.clear()

    def _dl_nested(*, repo_id: str, filename: str, revision: str) -> str:
        downloaded.append(filename)
        dst = dl_root / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((tmp_path / "remote" / filename).read_bytes())
        return str(dst)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _dl_nested)
    rel_p1 = f"nested/tier/pack-01{STQ_CONTAINER_EXT}"
    rel_p2 = f"nested/tier/pack-02{STQ_CONTAINER_EXT}"
    got = er.resolve_local_or_hf_quant_artifact(
        quant="org/repo-stq", fmt="stq", commit_sha="a" * 40, quant_file=rel_p1
    )
    assert downloaded == [rel_p1, rel_p2]
    with STQContainerReader(got) as r:
        assert r.read_section("payload") == b"nested-ok"
