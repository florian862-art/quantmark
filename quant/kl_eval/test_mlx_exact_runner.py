"""Exact full-vocab scoring of local MLX folders: tiny Muse Glimmer checkpoint with affine, TCQ and plain tensors."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from quant.kl_eval import exact_runner as er
from quant.kl_eval.loaders.mlx_adapter import MLXAdapter, dequant_mlx_affine
from quant.kl_eval.loaders.mlx_tcq import tcq_weight
from quant.kl_eval.test_mlx_adapter import pack_mlx, quantize_np

H, V, N_TCQ = 128, 320, 40
TEXT = dict(model_type="muse_glimmer_text", hidden_size=H, intermediate_size=256, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=V, sliding_window=16,
            layer_types=["sliding_attention", "full_attention"], layer_rope_theta=[500000.0, 0],
            tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)
VISION = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
              layer_types=["full_attention"])


def _tiny_mlx_glimmer(d):
    """Write a small MLX-style Glimmer folder; return the reference transformers model with the same weights."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformers.models.muse_glimmer")
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
           "text_config": TEXT, "vision_config": VISION, "out_hidden_size": 128, "projector_hidden_size": 64}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = transformers.AutoModelForImageTextToText.from_config(
        transformers.AutoConfig.from_pretrained(str(d)), dtype=torch.bfloat16).eval()  # keeps fp32 rotary tables
    rng = np.random.default_rng(0)
    q, trellis, out = {"bits": 4, "group_size": 32, "mode": "affine"}, {}, {}
    with torch.no_grad():
        for name, p in ref.named_parameters():
            mlx = name.replace("model.language_model.", "language_model.model.").replace("lm_head.", "language_model.lm_head.")
            mlx = mlx.removeprefix("model.") if name.startswith("model.vision") else mlx
            mod = mlx.removesuffix(".weight")
            if ".vision_tower." in name:
                out[mlx] = torch.zeros(3, 5)  # MLX layout differs; must not be read
            elif mlx.endswith("mlp.up_proj.weight"):
                o, i = p.shape  # trellis layout: [out / 32, in / 16, 2, n / 2]
                raw = rng.integers(0, 2**32, (o // 32, i // 16, 2, N_TCQ // 2), dtype=np.uint64).astype(np.uint32)
                suh, svh = torch.randn(i) * 0.05, torch.randn(o) * 0.05
                out.update({f"{mod}.trellis": torch.from_numpy(raw.view(np.int32)), f"{mod}.suh": suh, f"{mod}.svh": svh})
                trellis[mod] = N_TCQ
                p.copy_(tcq_weight(raw, suh, svh, n=N_TCQ, dtype=torch.bfloat16))
            elif p.ndim == 2 and "language_model" in mlx:
                bits = 3 if "down_proj" in mlx else 4
                codes, s, b = quantize_np(p.float().numpy(), bits, 32)
                packed = pack_mlx(codes, bits)
                s, b = torch.from_numpy(s), torch.from_numpy(b)
                out.update({mlx: torch.from_numpy(packed.view(np.int32).copy()), f"{mod}.scales": s, f"{mod}.biases": b})
                if bits != 4:
                    q[mod] = {"bits": bits, "group_size": 32}
                p.copy_(dequant_mlx_affine(packed, s, b, bits=bits, group_size=32, dtype=torch.bfloat16))
            else:
                out[mlx] = p.detach().clone()
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": q, "trellis": trellis}))
    return ref


def _logits(ref, ids):
    with torch.no_grad():
        return ref(input_ids=torch.from_numpy(ids)[None], use_cache=False).logits[0]


def test_mlx_folder_scores_like_the_dequantized_model(tmp_path):
    ref = _tiny_mlx_glimmer(tmp_path / "m")
    run, close = er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")
    ids = np.arange(3, 43, dtype=np.int64)
    pos = np.array([5, 17, 38])
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])


def test_mlx_folder_with_missing_or_extra_decoder_tensors_is_refused(tmp_path):
    from safetensors.torch import load_file

    _tiny_mlx_glimmer(tmp_path / "m")
    f = str(tmp_path / "m" / "model.safetensors")
    full = load_file(f)
    norm = "language_model.model.norm.weight"
    save_file({k: v for k, v in full.items() if k != norm}, f)
    with pytest.raises(ValueError, match="missing 1 required"):
        er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")
    save_file({**full, "language_model.model.layers.9.mlp.extra.weight": torch.zeros(2)}, f)
    with pytest.raises(ValueError, match="unmapped decoder"):
        er.make_mlx_row_logit_fn(tmp_path / "m", device="cpu")


GEMMA = dict(model_type="gemma4_text", hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
             head_dim=16, global_head_dim=16, num_experts=4, top_k_experts=2, enable_moe_block=True, vocab_size=V,
             vocab_size_per_layer_input=V, hidden_size_per_layer_input=0, num_kv_shared_layers=0, sliding_window=16,
             layer_types=["sliding_attention", "full_attention"], tie_word_embeddings=True, use_cache=False,
             pad_token_id=0, bos_token_id=2, eos_token_id=1)


def test_mlx_stacked_experts_fill_the_fused_gate_up_tensor(tmp_path):
    pytest.importorskip("transformers.models.gemma4")
    d = tmp_path / "g"
    d.mkdir()
    cfg = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "text_config": GEMMA}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    out = {}

    def put(mod, p):  # quantize [.., out, in] to 4 bit; return what the loader must produce
        rows = p.float().numpy().reshape(-1, p.shape[-1])
        codes, s, b = quantize_np(rows, 4, 32)
        lead = p.shape[:-1]
        w, s, b = (np.asarray(x).reshape(*lead, -1) for x in (pack_mlx(codes, 4), s, b))
        out.update({f"{mod}.weight": torch.from_numpy(w.view(np.int32).copy()),
                    f"{mod}.scales": torch.from_numpy(s.copy()), f"{mod}.biases": torch.from_numpy(b.copy())})
        return dequant_mlx_affine(w, s, b, bits=4, group_size=32, dtype=torch.bfloat16)

    with torch.no_grad():
        for name, p in ref.named_parameters():
            if p.ndim == 3:
                p.normal_(0, 0.05)
            mlx = "language_model." + name
            if name.endswith(".experts.gate_up_proj"):
                base = mlx.replace("gate_up_proj", "switch_glu.")
                p.copy_(torch.cat([put(base + n, half) for n, half in zip(("gate_proj", "up_proj"), p.chunk(2, dim=1))], 1))
            elif name.endswith(".experts.down_proj"):
                p.copy_(put(mlx.replace("down_proj", "switch_glu.down_proj"), p))
            elif p.ndim == 2 and name.endswith("_proj.weight"):
                p.copy_(put(mlx.removesuffix(".weight"), p))
            else:
                out[mlx] = p.detach().clone()
        for name, b in ref.named_buffers():
            if name.endswith("layer_scalar"):
                b.fill_(0.75)
                out["language_model." + name] = b.detach().clone()
    assert sum(".switch_glu.up_proj.weight" in k for k in out) == 2
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": {"bits": 4, "group_size": 32}}))
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    run, close = er.make_mlx_row_logit_fn(d, device="cpu")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])

    del out["language_model.model.layers.1.experts.switch_glu.up_proj.weight"]
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    with pytest.raises(ValueError):
        er.make_mlx_row_logit_fn(d, device="cpu")


def _put_tcq(out, trellis, mod, shape, rng, n=N_TCQ, codebook="pair1-w16"):
    """Store a random TCQ matrix ``[out, in]`` or expert stack ``[E, out, in]``, padded to 128; return its weight."""
    *lead, o, i = shape
    op, ip = (-(-d // 128) * 128 for d in (o, i))
    raw = rng.integers(0, 2**32, (*lead, op // 32, ip // 16, 2, n // 2), dtype=np.uint64).astype(np.uint32)
    suh, svh = (torch.from_numpy(rng.normal(0, 0.05, (*lead, d)).astype(np.float32)) for d in (ip, op))
    out.update({f"{mod}.trellis": torch.from_numpy(raw.view(np.int32)), f"{mod}.suh": suh, f"{mod}.svh": svh})
    trellis[mod] = n
    one = lambda *x: tcq_weight(raw[x], suh[x], svh[x], n=n, codebook=codebook, shape=(o, i), dtype=torch.bfloat16)
    return torch.stack([one(x) for x in range(lead[0])]) if lead else one()


@pytest.mark.parametrize("n, book", [(N_TCQ, "pair1-w16"), (72, "spec1-w16")])
@pytest.mark.parametrize("fused", [True, False])
def test_mlx_tcq_expert_stacks_and_padded_matrices(tmp_path, fused, n, book):
    """TCQ experts ``[E, ...]``, with gate + up fused or apart, and matrices that are not multiples of 128."""
    pytest.importorskip("transformers.models.gemma4")
    d = tmp_path / "g"
    d.mkdir()
    cfg = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
           "text_config": {**GEMMA, "hidden_size": 128, "intermediate_size": 160, "moe_intermediate_size": 192}}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    rng = np.random.default_rng(0)
    out, trellis, experts = {}, {}, {}
    put = lambda mod, shape: _put_tcq(out, trellis, mod, shape, rng, n=n, codebook=book)
    with torch.no_grad():
        for name, p in ref.named_parameters():
            mlx = "language_model." + name
            if name.endswith(".experts.gate_up_proj"):
                base = mlx.replace("gate_up_proj", "switch_glu.")
                halves = [(*p.shape[:1], p.shape[1] // 2, p.shape[2])] * 2
                p.copy_(put(base + "gate_up_proj", p.shape) if fused else torch.cat(
                    [put(base + leaf, h) for leaf, h in zip(("gate_proj", "up_proj"), halves)], 1))
            elif name.endswith(".experts.down_proj"):
                mod = mlx.replace("down_proj", "switch_glu.down_proj")
                p.copy_(put(mod, p.shape))
                experts[f"{mod}.weight"] = p.detach()
            elif ".mlp." in name and p.ndim == 2:
                p.copy_(put(mlx.removesuffix(".weight"), p.shape))
            elif name.endswith("embed_tokens.weight"):
                codes, s, b = quantize_np(p.float().numpy(), 4, 32)
                packed = pack_mlx(codes, 4)
                s, b = torch.from_numpy(s), torch.from_numpy(b)
                out.update({mlx: torch.from_numpy(packed.view(np.int32).copy()),
                            mlx.replace(".weight", ".scales"): s, mlx.replace(".weight", ".biases"): b})
                p.copy_(dequant_mlx_affine(packed, s, b, bits=4, group_size=32, dtype=torch.bfloat16))
            else:
                p.normal_(0, 0.05) if p.ndim > 1 else None
                out[mlx] = p.detach().clone()
        for name, b in ref.named_buffers():
            if name.endswith("layer_scalar"):
                b.fill_(0.75)
                out["language_model." + name] = b.detach().clone()
    assert any(k.endswith(".mlp.up_proj") for k in trellis)
    assert out["language_model.model.layers.0.mlp.up_proj.svh"].shape == (256,)  # 160 rows, padded
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": {"bits": 4, "group_size": 32}, "trellis": trellis,
                                               "trellis_codebook": book}))
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    run, close = er.make_mlx_row_logit_fn(d, device="cpu")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])

    shapes = {k: tuple(w.shape) for k, w in experts.items()}  # the same stacks, cropped by the adapter itself
    adapter = MLXAdapter(d, tcq_shapes=shapes)
    assert shapes and all(torch.equal(adapter.load_tensor(k), w) for k, w in experts.items())
    k, (e, o, i) = next(iter(shapes.items()))
    for bad in ((e + 1, o, i), (o, i), (e, o + 128, i)):
        with pytest.raises(ValueError, match="tcq_shapes"):
            MLXAdapter(d, tcq_shapes={k: bad})


@pytest.mark.parametrize("converted", [True, False])
def test_mlx_qwen3_5_conv1d_and_shifted_norms(tmp_path, converted):
    """mlx-vlm stores the Qwen3.5 / 3.8 conv1d channels-last and its RMSNorm weights as 1 + w."""
    pytest.importorskip("transformers.models.qwen3_5")
    d = tmp_path / "q"
    d.mkdir()
    text = dict(model_type="qwen3_5_text", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=V, linear_conv_kernel_dim=4,
                linear_key_head_dim=32, linear_value_head_dim=32, linear_num_key_heads=4, linear_num_value_heads=4,
                layer_types=["linear_attention", "full_attention"], tie_word_embeddings=False, pad_token_id=0,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                 "mrope_section": [2, 1, 1], "mrope_interleaved": True})
    cfg = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": text}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    rng = np.random.default_rng(0)
    out, trellis, shifted = {}, {}, 0
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if ".visual." in name:
                continue
            mlx = name.replace("model.language_model.", "language_model.model.").replace("lm_head.", "language_model.lm_head.")
            mod = mlx.removesuffix(".weight")
            if name.endswith(".conv1d.weight"):
                out[mlx] = p.detach().transpose(1, 2).clone() if converted else p.detach().clone()
            elif p.ndim == 2 and p.shape[0] % 128 == 0 and "lm_head" not in name:
                p.copy_(_put_tcq(out, trellis, mod, p.shape, rng))
            elif name.endswith("lm_head.weight"):
                codes, s, b = quantize_np(p.float().numpy(), 4, 32)
                packed = pack_mlx(codes, 4)
                s, b = torch.from_numpy(s), torch.from_numpy(b)
                out.update({mlx: torch.from_numpy(packed.view(np.int32).copy()), f"{mod}.scales": s, f"{mod}.biases": b})
                p.copy_(dequant_mlx_affine(packed, s, b, bits=4, group_size=32, dtype=torch.bfloat16))
            elif p.ndim == 1 and "linear_attn.norm" not in name and name.endswith("norm.weight"):
                stored = 1 + torch.randn_like(p) * 0.2
                stored[:2] = torch.tensor([0.05005, 0.2002])  # stored - 1 has no exact bf16 value
                if converted:
                    p.data = stored.float() - 1
                    out[mlx] = stored
                else:
                    out[mlx] = p.copy_(stored - 1).detach().clone()
                shifted += 1
            else:
                out[mlx] = p.detach().clone()
    assert shifted == 7 and any("linear_attn" in k for k in trellis)
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": {"bits": 4, "group_size": 32}, "trellis": trellis}))
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    run, close = er.make_mlx_row_logit_fn(d, device="cpu")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])


def test_mlx_qwen3_5_without_conv1d_is_refused():
    """Without a conv1d weight nothing shows if the norms are w or 1 + w."""
    class Qwen3_5RMSNorm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(8, device="meta"))

    adapter = SimpleNamespace(format_name="mlx", list_tensors=lambda: ["norm.weight"], tensor_kind=lambda k: "plain",
                              load_tensor=lambda k, **_: torch.ones(8))
    model = torch.nn.Sequential()
    model.add_module("norm", Qwen3_5RMSNorm())
    with pytest.raises(ValueError, match="no conv1d weights"):
        er._materialize_utq_adapter_into_skeleton(model, adapter, dtype=torch.bfloat16, device_map=None,
                                                  default_device=torch.device("cpu"))


@pytest.mark.parametrize("form", ["affine", "tcq", "tcq_fused", "table_file"])
def test_mlx_qwen4_moe_experts_and_ngram_table(tmp_path, monkeypatch, form):
    """mlx-vlm keeps Qwen4 experts under ``mlp.switch_mlp`` and the n-gram table in ``.shards.N``."""
    pytest.importorskip("transformers.models.qwen4_moe")
    d = tmp_path / "q4"
    d.mkdir()
    text = dict(model_type="qwen4_moe_text", hidden_size=128, moe_intermediate_size=128, num_hidden_layers=2,
                shared_expert_intermediate_size=128, num_experts=4, num_experts_per_tok=2, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, vocab_size=V, linear_key_head_dim=32, linear_value_head_dim=32,
                linear_num_key_heads=4, linear_num_value_heads=4, hc_count=2, hc_lowrank=32, ple_layer_ids=[1],
                ple_embed_dim=128, ngram_vocab_size_base=50, heads_per_ngram=2, split_ngram_parts=4,
                indexer_n_heads=2, indexer_head_dim=32, indexer_budget=16, tie_word_embeddings=False, pad_token_id=0,
                eos_token_id=1, layer_types=["linear_attention", "full_attention"],
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                 "mrope_section": [2, 1, 1], "mrope_interleaved": True})
    cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": text}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    rng = np.random.default_rng(0)
    out, trellis, seen = {}, {}, set()

    def affine(mod, w):
        codes, s, b = quantize_np(w.float().numpy(), 4, 32)
        packed = pack_mlx(codes, 4)
        s, b = torch.from_numpy(s), torch.from_numpy(b)
        out.update({f"{mod}.weight": torch.from_numpy(packed.view(np.int32).copy()), f"{mod}.scales": s, f"{mod}.biases": b})
        return dequant_mlx_affine(packed, s, b, bits=4, group_size=32, dtype=torch.bfloat16)

    def put(mod, w):
        if form in ("affine", "table_file"):
            return affine(mod, w)
        return _put_tcq(out, trellis, mod, w.shape, rng)

    with torch.no_grad():
        for name, p in ref.named_parameters():
            if ".visual." in name:
                continue
            mlx = name.replace("model.language_model.", "language_model.model.").replace("lm_head.", "language_model.lm_head.")
            mod = mlx.removesuffix(".weight").replace(".mlp.experts.", ".mlp.switch_mlp.")
            if name.endswith(".experts.gate_up_proj"):
                seen.add("gate_up")
                pair = [mod.replace("gate_up_proj", x) for x in ("gate_proj", "up_proj")]
                p.copy_(put(mod, p) if form == "tcq_fused" else
                        torch.cat([put(m, w.contiguous()) for m, w in zip(pair, p.chunk(2, 1))], 1))
            elif name.endswith(".experts.down_proj"):
                seen.add("down")
                p.copy_(put(mod, p))
            elif name.endswith("ngram_embedding.weight"):
                seen.add("table")
                p.copy_(torch.cat([affine(f"{mod}.shards.{i}", w) for i, w in enumerate(p.chunk(12))]))
                assert f"{mod}.shards.11.weight" in out  # 10 and 11 must not sort before 2
            elif name.endswith("lm_head.weight") or name.endswith("embed_tokens.weight"):
                p.copy_(affine(mod, p))
            elif name.endswith("conv1d.weight") and p.ndim == 3:
                seen.add("conv")
                out[mlx] = p.detach().transpose(1, 2).clone()
            else:
                out[mlx] = p.detach().clone()
        kept = ref.state_dict()
        out.update({k.replace("model.language_model.", "language_model.model."):  # int64 hash constants
                    b.int() if form == "tcq" and ".ngram_heads_" in k else b.clone()
                    for k, b in ref.named_buffers() if k in kept and ".visual." not in k})
    assert seen == {"gate_up", "down", "table", "conv"} and sum(".ngram_heads_" in k for k in out) == 2
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    full = {**cfg, "quantization": {"bits": 4, "group_size": 32}, **({"trellis": trellis} if trellis else {})}
    (d / "config.json").write_text(json.dumps(full))
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    if form == "table_file":  # the MPS path for the table, run on the CPU
        made, map_file = [], er._map_table_file
        monkeypatch.setattr(er.tempfile, "tempdir", str(tmp))
        monkeypatch.setattr(er, "_wants_table_file", lambda *_: True)
        monkeypatch.setattr(er.shutil, "disk_usage", lambda p: SimpleNamespace(free=1 << 40))
        monkeypatch.setattr(er, "_map_table_file", lambda *a: made.append(list(tmp.iterdir())) or map_file(*a))
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    dtypes, set_tensor = {}, er._set_submodule_tensor
    monkeypatch.setattr(er, "_set_submodule_tensor", lambda m, n, t, **k: dtypes.update({n: t.dtype}) or set_tensor(m, n, t, **k))
    run, close = er.make_mlx_row_logit_fn(d, device="cpu", qwen4_norms="w")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])
    assert [t for n, t in dtypes.items() if ".ngram_heads_" in n] == [torch.int64] * 2

    if form == "table_file":
        assert made == [[]]  # used once, and even an open file has no name that a killed run could leave behind

    norms = [f"{n}.weight".replace("model.language_model.", "language_model.model.") for n, m in ref.named_modules()
             if type(m).__name__ == "Qwen4MoeTextRMSNorm"]
    assert len(norms) > 5 and set(norms) <= set(out)
    with pytest.raises(ValueError, match="does not say if"):
        er.make_mlx_row_logit_fn(d, device="cpu")
    save_file({k: v.contiguous().float() + 1 if k in norms else v.contiguous() for k, v in out.items()},
              str(d / "model.safetensors"))
    run, close = er.make_mlx_row_logit_fn(d, device="cpu", qwen4_norms="1+w")
    assert torch.equal(run(ids, pos), got)
    close()

    gone = next(k for k in out if ".shards.7." in k)  # a table with a hole must be refused, not closed up
    save_file({k: v.contiguous() for k, v in out.items() if k.rsplit(".", 1)[0] != gone.rsplit(".", 1)[0]},
              str(d / "model.safetensors"))
    with pytest.raises(ValueError, match="non-contiguous shard"):
        er.make_mlx_row_logit_fn(d, device="cpu", qwen4_norms="1+w")


NEMOTRON = dict(hidden_size=128, intermediate_size=96, num_hidden_layers=3, hybrid_override_pattern="ME*", vocab_size=V,
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, mamba_num_heads=8, mamba_head_dim=32,
                ssm_state_size=16, conv_kernel=4, expand=2, n_groups=2, n_routed_experts=4, n_shared_experts=1,
                num_experts_per_tok=2, moe_intermediate_size=160, moe_shared_expert_intermediate_size=192,
                n_group=1, topk_group=1, tie_word_embeddings=False, pad_token_id=0, bos_token_id=1, eos_token_id=2)


def _tiny_mlx_nemotron_h(d, form):
    """Write a small mlx-lm style Nemotron-H folder; return the reference model with the same weights and the folder's tensors."""
    pytest.importorskip("transformers.models.nemotron_h")
    d.mkdir()
    cfg = {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h", **NEMOTRON}
    (d / "config.json").write_text(json.dumps(cfg))
    torch.manual_seed(0)
    ref = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    ref = type(ref)._from_config(ref.config, dtype=torch.bfloat16).eval()
    for name, m in ref.named_modules():
        if name.endswith(".mixer.gate"):
            m.float()  # transformers 5.5.4 builds the router in BF16; ``from_pretrained`` keeps it in FP32
    rng = np.random.default_rng(0)
    out, trellis, stacks = {}, {}, {}
    with torch.no_grad():
        for name, t in ref.state_dict().items():
            if t.is_floating_point() and t.ndim > 1:
                t.normal_(0, 0.05)
            mlx = name.replace("model.", "backbone.", 1)
            if ".mixer.experts." in name:
                pfx, leaf = mlx.split(".experts.")
                mod = f"{pfx}.switch_mlp.{ {'up_proj': 'fc1', 'down_proj': 'fc2'}[leaf] }"
                if form == "tcq":
                    t.copy_(_put_tcq(out, trellis, mod, tuple(t.shape), rng))
                else:
                    stacks[mod] = t
            elif name.endswith("conv1d.weight"):
                out[mlx] = t.transpose(1, 2).clone()  # MLX keeps the channels last
            elif name.endswith("e_score_correction_bias"):
                t.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))  # exact only in FP32
                out[mlx] = t.clone()
            elif name.endswith(("q_proj.weight", "embeddings.weight", "lm_head.weight")):
                stacks[mlx.removesuffix(".weight")] = t
            else:
                out[mlx] = t.clone()
        for mod, t in stacks.items():
            codes, s, b = quantize_np(t.float().reshape(-1, t.shape[-1]).numpy(), 4, 32)
            packed = pack_mlx(codes, 4)
            s, b = torch.from_numpy(s), torch.from_numpy(b)
            t.copy_(dequant_mlx_affine(packed, s, b, bits=4, group_size=32, dtype=torch.bfloat16).reshape(t.shape))
            lead = t.shape[:-1]
            out.update({f"{mod}.weight": torch.from_numpy(packed.view(np.int32).copy()).reshape(*lead, -1),
                        f"{mod}.scales": s.reshape(*lead, -1), f"{mod}.biases": b.reshape(*lead, -1)})
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text(json.dumps({**cfg, "quantization": {"bits": 4, "group_size": 32}, "trellis": trellis}))
    return ref, out


@pytest.mark.parametrize("form", ["affine", "tcq"])
def test_mlx_nemotron_h_names_experts_and_fp32_router(tmp_path, form):
    """``backbone.`` names, experts as ``switch_mlp.fc1`` / ``.fc2``, and the router stays in FP32."""
    d = tmp_path / "n"
    ref, out = _tiny_mlx_nemotron_h(d, form)
    ids, pos = np.arange(3, 43, dtype=np.int64), np.array([5, 17, 38])
    run, close = er.make_mlx_row_logit_fn(d, device="cpu")
    got = run(ids, pos)
    close()
    assert torch.equal(got, _logits(ref, ids)[torch.from_numpy(pos)])

    model = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    _materialize(model, MLXAdapter(d))
    want, got = ref.state_dict(), model.state_dict()
    for name, t in got.items():
        assert t.dtype == want[name].dtype and torch.equal(t, want[name]), name
    fp32 = {n.rpartition("mixer.")[2] for n, t in got.items() if t.dtype == torch.float32}
    assert fp32 == {"gate.weight", "gate.e_score_correction_bias"}

    save_file({**{k: v.contiguous() for k, v in out.items()}, "backbone.layers.0.mixer.other.weight": torch.zeros(4, 4)},
              str(d / "model.safetensors"))
    with pytest.raises(ValueError, match="unmapped decoder tensor.*mixer.other.weight"):
        er.make_mlx_row_logit_fn(d, device="cpu")

    out = {k: v for k, v in out.items() if ".switch_mlp.fc2." not in k}
    save_file({k: v.contiguous() for k, v in out.items()}, str(d / "model.safetensors"))
    cfg = json.loads((d / "config.json").read_text())
    cfg["trellis"] = {k: n for k, n in cfg["trellis"].items() if not k.endswith("fc2")}
    (d / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="missing .* required decoder weight"):
        er.make_mlx_row_logit_fn(d, device="cpu")


@pytest.mark.parametrize("fmt, model_type", [("utq", "nemotron_h"), ("mlx", "nemotron_h_other")])
def test_nemotron_h_names_are_for_its_mlx_folders_only(tmp_path, fmt, model_type):
    """Another format or another family never reads the ``backbone.`` names."""
    d = tmp_path / "n"
    _tiny_mlx_nemotron_h(d, "affine")
    model = er._build_empty_utq_skeleton(d, dtype=torch.bfloat16)
    model.config.model_type = model_type
    adapter = MLXAdapter(d)
    adapter.format_name = fmt
    with pytest.raises(ValueError, match="missing .* required decoder weight.*model.embeddings.weight"):
        _materialize(model, adapter)


def _norm_model(cls_name, fmt, stored):
    """One-norm skeleton, and an adapter whose folder has a converted conv1d and this stored norm weight."""
    def init(self):
        torch.nn.Module.__init__(self)
        self.weight = torch.nn.Parameter(torch.empty(8, device="meta"))

    model = torch.nn.Module()
    model.norm = type(cls_name, (torch.nn.Module,), {"__init__": init})()
    tensors = {"norm.weight": torch.full((8,), stored), "mtp.x.conv1d.weight": torch.zeros(8, 4, 1)}
    return model, SimpleNamespace(format_name=fmt, list_tensors=lambda: list(tensors), tensor_kind=lambda k: "plain",
                                  load_tensor=lambda k, device=None, dtype=None: tensors[k].to(dtype=dtype))


def _materialize(model, adapter, **kw):
    er._materialize_utq_adapter_into_skeleton(model, adapter, dtype=torch.bfloat16, device_map=None,
                                              default_device=torch.device("cpu"), **kw)


@pytest.mark.parametrize("cls_name", sorted(er._MLX_QWEN4_NORMS))
@pytest.mark.parametrize("stored, layout, want", [
    (0.5, "1+w", -0.5), (0.5, "w", 0.5),  # looks like w, can be either
    (2.0, "w", 2.0), (2.0, "1+w", 1.0),  # looks like 1 + w, can be either
    (0.05, "1+w", 0.05000000074505806 - 1),  # not a bf16 value, so it needs the FP32 load
])
def test_qwen4_norm_layout_is_stated_and_never_guessed(cls_name, stored, layout, want):
    model, adapter = _norm_model(cls_name, "mlx", stored)
    with pytest.raises(ValueError, match="--mlx-qwen4-norms w or --mlx-qwen4-norms 1\\+w"):
        _materialize(model, adapter)
    with pytest.raises(ValueError, match="must be one of"):
        _materialize(model, adapter, qwen4_norms="guess")
    _materialize(model, adapter, qwen4_norms=layout)
    assert torch.equal(model.norm.weight.float(), torch.full((8,), want, dtype=torch.float32))


@pytest.mark.parametrize("cls_name, fmt", [("Qwen3_5RMSNorm", "mlx"), ("LayerNorm", "mlx"), ("Qwen4TextRMSNorm", "utq")])
def test_qwen4_norm_layout_is_refused_for_other_folders(cls_name, fmt):
    model, adapter = _norm_model(cls_name, fmt, 0.5)
    with pytest.raises(ValueError, match="only for MLX folders of Qwen4"):
        _materialize(model, adapter, qwen4_norms="w")
    _materialize(model, adapter)
    assert model.norm.weight[0].item() == (-0.5 if cls_name == "Qwen3_5RMSNorm" else 0.5)  # its own rule still holds


@pytest.mark.parametrize("fmt, width, files", [("mlx", 8, 1), ("mlx", 9, 1), ("utq", 8, 0)])
def test_table_file_is_for_mlx_only_and_never_left_behind(tmp_path, monkeypatch, fmt, width, files):
    model = torch.nn.Module()
    model.ngram_embedding = torch.nn.Embedding(6, 8, device="meta")
    adapter = SimpleNamespace(
        format_name=fmt, list_tensors=lambda: ["ngram_embedding.shard_0.weight", "ngram_embedding.shard_1.weight"],
        tensor_kind=lambda k: "plain",
        load_tensor=lambda k, **_: torch.full((3, 8 if "_0" in k else width), 1.0 + ("_1" in k), dtype=torch.bfloat16))
    opened, open_file = [], er._open_table_file
    monkeypatch.setattr(er.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(er, "_wants_table_file", lambda *_: True)
    monkeypatch.setattr(er.shutil, "disk_usage", lambda p: SimpleNamespace(free=1 << 40))
    monkeypatch.setattr(er, "_open_table_file", lambda n: opened.append(open_file(n)) or opened[-1])
    load = lambda: er._materialize_utq_adapter_into_skeleton(model, adapter, dtype=torch.bfloat16, device_map=None,
                                                             default_device=torch.device("cpu"))
    if width == 8:
        load()
        assert model.ngram_embedding.weight.tolist() == [[1.0] * 8] * 3 + [[2.0] * 8] * 3
    else:
        with pytest.raises(ValueError, match="does not fit") as caught:
            load()
        assert caught.tb is not None  # the traceback still holds the frame, so only an explicit close can close the file
    assert len(opened) == files and all(fh.closed for fh in opened) and not list(tmp_path.iterdir())


def test_table_file_is_closed_when_mapping_fails(tmp_path, monkeypatch):
    model = torch.nn.Module()
    model.ngram_embedding = torch.nn.Embedding(6, 8, device="meta")
    adapter = SimpleNamespace(
        format_name="mlx", list_tensors=lambda: [f"ngram_embedding.shard_{i}.weight" for i in (0, 1)],
        tensor_kind=lambda k: "plain", load_tensor=lambda k, **_: torch.zeros(3, 8, dtype=torch.bfloat16))
    opened = []

    def no_map(fh, *_):
        opened.append(fh)
        raise OSError("mmap failed")

    monkeypatch.setattr(er.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(er, "_wants_table_file", lambda *_: True)
    monkeypatch.setattr(er.shutil, "disk_usage", lambda p: SimpleNamespace(free=1 << 40))
    monkeypatch.setattr(er, "_map_table_file", no_map)
    with pytest.raises(OSError, match="mmap failed") as caught:
        _materialize(model, adapter)
    assert caught.tb is not None and [fh.closed for fh in opened] == [True]


@pytest.mark.parametrize("name, leaves, formats", [
    ("experts.switch_glu", ("gate_proj", "up_proj"), ("mlx", "utq")),
    ("experts.switch_glu", ("gate_up_proj",), ("mlx",)),
    ("switch_mlp", ("gate_proj", "up_proj"), ("mlx",)),
    ("switch_mlp", ("gate_up_proj",), ("mlx",)),
])
@pytest.mark.parametrize("fmt", ["mlx", "utq"])
def test_new_expert_names_are_for_mlx_only(name, leaves, formats, fmt):
    """The split ``switch_glu`` names stay shared; ``switch_mlp`` and the fused name are read from MLX folders only."""
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    model.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(2, 8, 4, device="meta"))
    want = torch.arange(64, dtype=torch.bfloat16).view(2, 8, 4)
    stored = {f"mlp.{name}.{leaf}.weight": t for leaf, t in zip(leaves, want.chunk(len(leaves), 1))}
    adapter = SimpleNamespace(format_name=fmt, list_tensors=lambda: list(stored), tensor_kind=lambda k: "plain",
                              load_tensor=lambda k, **_: stored[k])
    if fmt in formats:
        _materialize(model, adapter)
        assert torch.equal(model.mlp.experts.gate_up_proj, want)
    else:
        with pytest.raises(Exception, match="gate_up_proj"):
            _materialize(model, adapter)


def test_table_file_only_beside_mps_and_with_room(tmp_path, monkeypatch, capsys):
    cpu, mps, big = torch.device("cpu"), torch.device("mps"), 38 << 30
    assert er._wants_table_file(mps, cpu, big)
    assert not (er._wants_table_file(cpu, cpu, big) or er._wants_table_file(mps, mps, big)
                or er._wants_table_file(mps, cpu, 1 << 20))
    monkeypatch.setattr(er.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(er.shutil, "disk_usage", lambda p: SimpleNamespace(free=40 << 30))
    assert er._open_table_file(big) is None and not list(tmp_path.iterdir())
    assert "keeping it in memory" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["experts.switch_glu", "switch_mlp", "experts"])
def test_mlx_fused_tcq_experts_with_ambiguous_padding_are_refused(name):
    """100 rows each for gate and up: padded apart or together, both give 256 stored rows."""
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Module()
    model.mlp.experts.gate_up_proj = torch.nn.Parameter(torch.empty(2, 200, 128, device="meta"))
    adapter = SimpleNamespace(format_name="mlx", list_tensors=lambda: [f"mlp.{name}.gate_up_proj.weight"],
                              tensor_kind=lambda k: "tcq", load_tensor=lambda k, **_: torch.zeros(2, 256, 128))
    with pytest.raises(ValueError, match="ambiguous"):
        er._materialize_utq_adapter_into_skeleton(model, adapter, dtype=torch.bfloat16, device_map=None,
                                                  default_device=torch.device("cpu"))


@pytest.mark.parametrize("stored, shape, tcq, fits", [
    ((256, 768), (192, 704), True, True), ((4, 256, 768), (4, 192, 704), True, True),
    ((256, 768), (128, 704), True, False),  # a whole block too many
    ((256, 768), (192, 704), False, False), ((3, 256, 768), (4, 192, 704), True, False),
    ((8, 4, 1), (8, 1, 4), False, True), ((8, 1, 4), (8, 1, 4), False, True), ((8, 5, 1), (8, 1, 4), False, False),
])
def test_fit_mlx_tensor(stored, shape, tcq, fits):
    t = er._fit_mlx_tensor(torch.zeros(stored), shape, tcq=tcq)
    assert tuple(t.shape) == (shape if fits else stored)


@pytest.mark.parametrize("fmt", [["--format", "mlx"], ["--quant-format", "mlx"],
                                 ["--quant-format", "mlx", "--format", "hf"]])
@pytest.mark.parametrize("given", [[], ["--disk-size-gib", "1.0"], ["--effective-bpw", "4.5"]])
def test_mlx_eval_needs_explicit_size_and_bpw(monkeypatch, capsys, fmt: list[str], given: list[str]) -> None:
    """The generic header report inflates the bpw of MLX folders, so an MLX eval must not fall back to it."""
    def _no_measure(**_):
        raise AssertionError("auto-measure must not run for MLX")

    monkeypatch.setattr(er, "_auto_measure_footprint", _no_measure)
    with pytest.raises(SystemExit) as e:
        er.run_exact_full_standard_cli(["--model", "muse-glimmer-30b", "--quant", "org/Model-MLX", *fmt,
                                        "--commit-sha", "a" * 40, "--out", "unused.json", *given])
    assert e.value.code == 2
    assert "--disk-size-gib and --effective-bpw" in capsys.readouterr().err


@pytest.mark.parametrize("extra, layout", [([], None), (["--mlx-qwen4-norms", "w"], "w"), (["--mlx-qwen4-norms", "1+w"], "1+w")])
def test_mlx_eval_passes_the_norm_layout_on(tmp_path, monkeypatch, extra, layout) -> None:
    seen = {}

    def _make_mlx(art, **kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(er, "ensure_public_exact_teacher_pack", lambda **_: tmp_path)
    monkeypatch.setattr(er.tp, "load_public_exact_teacher_pack", lambda _: ({}, [], None, None, None, None))
    monkeypatch.setattr(er, "build_v1_1_submission_payload", lambda **kw: seen.update(sealed=kw["mlx_qwen4_norms"]) or {})
    monkeypatch.setattr(er.vs, "validate_submission_dict", lambda *_, **__: [])
    monkeypatch.setattr(er, "make_mlx_row_logit_fn", _make_mlx)
    with pytest.raises(RuntimeError, match="stop here"):
        er.run_exact_full_standard_cli(["--model", "muse-glimmer-30b", "--quant", "org/Model-MLX", "--format", "mlx",
                                        "--commit-sha", "a" * 40, "--out", "unused.json", "--disk-size-gib", "1",
                                        "--effective-bpw", "4", "--local-path", str(tmp_path), *extra])
    assert seen["qwen4_norms"] == seen["sealed"] == layout


def test_norm_layout_option_is_for_mlx_only(capsys) -> None:
    with pytest.raises(SystemExit):
        er.run_exact_full_standard_cli(["--model", "muse-glimmer-30b", "--quant", "org/M", "--format", "gguf",
                                        "--commit-sha", "a" * 40, "--out", "unused.json", "--mlx-qwen4-norms", "w"])
    assert "only for --format mlx" in capsys.readouterr().err


@pytest.mark.parametrize("layout", [None, "w", "1+w"])
@pytest.mark.parametrize("backend", ["auto", "mlx"])
def test_verify_fast_dispatches_mlx(tmp_path: Path, monkeypatch, backend: str, layout) -> None:
    """`verify-fast` loads an `mlx` submission with the MLX path, not the generic HF one."""
    from quant.kl_eval import verify_fast as vf

    sub = tmp_path / "sub.json"
    sub.write_text(json.dumps({
        "model_family": "muse-glimmer-30b", "format": "mlx", "hf_repo": "org/Model-MLX",
        "commit_sha": "a" * 40, "quant_file": "", "slug": "model-mlx",
        **({"mlx_qwen4_norms": layout} if layout else {}),
    }), encoding="utf-8")
    seen: dict = {}

    def _row_fn(ids, mask):
        raise AssertionError("scoring is stubbed")

    def _make_mlx(art, *, variant=None, device="auto", qwen4_norms=None):
        seen.update(art=art, variant=variant, device=device, qwen4_norms=qwen4_norms)
        return _row_fn, lambda: seen.update(closed=True)

    def _verify(**kwargs):
        seen["row_fn"] = kwargs["row_logit_fn"]
        return {"status": "verified"}

    monkeypatch.setattr(vf.er, "ensure_public_exact_teacher_pack", lambda **_: tmp_path)
    monkeypatch.setattr(vf.tp, "load_public_exact_teacher_pack", lambda _: ({}, [], None, None, None, None))
    monkeypatch.setattr(vf.er, "make_mlx_row_logit_fn", _make_mlx)
    monkeypatch.setattr(vf, "verify_submission_fast", _verify)

    rc = vf.main([str(sub), "--backend", backend, "--local-path", str(tmp_path), "--device", "cpu"])
    assert rc == 0
    assert Path(seen["art"]) == tmp_path
    assert seen["variant"] is None and seen["device"] == "cpu"
    assert seen["row_fn"] is _row_fn and seen["closed"] is True
    assert seen["qwen4_norms"] == layout  # as the submission states it

    args = [str(sub), "--local-path", str(tmp_path), "--device", "cpu", "--mlx-qwen4-norms", "1+w"]
    if layout == "w":  # the option fills a gap, it can't contradict the submission
        with pytest.raises(SystemExit):
            vf.main([*args, "--backend", backend])
    else:
        assert vf.main([*args, "--backend", backend]) == 0 and seen["qwen4_norms"] == "1+w"
    with pytest.raises(SystemExit):
        vf.main([*args, "--backend", "hf"])


def test_submission_seals_the_norm_layout() -> None:
    """The layout decides the score, so it is part of the submission and of its digest."""
    path = next(p for p in sorted(Path(__file__).parents[2].glob("submissions/qwen4/**/*.json"))
                if '"row_receipts"' in p.read_text(encoding="utf-8"))
    old = json.loads(path.read_text(encoding="utf-8"))
    manifest = {**old, "tokenizer_fingerprint_sha256": old["tokenizer_hash"], "public_pack_sha256": old["corpus_sha256"]}
    same = ("model_family", "slug", "display_label", "provider", "hf_repo", "commit_sha", "quant_file", "file_sha256",
            "disk_size_gib", "runner", "hardware", "submitter", "row_receipts", "suite_complete")
    memory = [k for k in old if k in ("gpu_vram_gib", "ram_offload_gib") or k.endswith(("_excluded_gib", "_overhead_gib"))]

    def build(fmt="mlx", **kw):
        return er.build_v1_1_submission_payload(manifest=manifest, fmt=fmt, effective_bpw=old.get("effective_bpw"),
                                                routed_bpw=None, **{k: old[k] for k in (*same, *memory)}, **kw)

    check = lambda p: er.vs.validate_submission_dict(p, where="x", check_hf=False)
    plain = build()
    assert check(plain) == [] and "mlx_qwen4_norms" not in plain
    for layout in er.vs.MLX_QWEN4_NORM_LAYOUTS:
        sealed = build(mlx_qwen4_norms=layout)
        assert check(sealed) == [] and sealed["mlx_qwen4_norms"] == layout
        del sealed["mlx_qwen4_norms"]
        assert er.compute_v1_1_run_digest(sealed) != sealed["run_digest_sha256"]
    for bad in ("1 + w", "", True, ["w"]):
        assert any("mlx_qwen4_norms must be one of" in e for e in check(build(mlx_qwen4_norms=bad)))
    assert any("only for format mlx" in e for e in check(build(fmt="gguf", mlx_qwen4_norms="w")))
