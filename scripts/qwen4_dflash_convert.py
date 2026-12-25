"""Convert RadixArk's Qwen4-35B-A3B-Dflash2 safetensors to an ie-serve GGUF."""

import argparse
import json
from pathlib import Path

import gguf
import ml_dtypes  # Register bfloat16 with NumPy for safetensors.
import numpy as np
from safetensors import safe_open


def tensor_map(n_layers):
    names = {
        "hidden_norm.weight": "enc.output_norm.weight",
        "norm.weight": "output_norm.weight",
        "fc.weight": "fc.weight",
        "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
        "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
        "candidate_selector.successor_codebook": "selector_successor.weight",
    }
    parts = {
        "input_layernorm.weight": "attn_norm.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
        "attention_conv.base_kernel": "attn_conv_base",
        "mlp_conv.base_kernel": "ffn_conv_base",
        "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
        "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
    }
    for i in range(n_layers):
        for old, new in parts.items():
            names[f"layers.{i}.{old}"] = f"blk.{i}.{new}"
    return names


def convert(src, dest):
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    df = cfg["dflash_config"]
    if (cfg["hidden_size"], cfg["vocab_size"], cfg["num_hidden_layers"], df["target_layer_ids"]) != (
        2048, 248320, 5, [19, 23, 27, 31, 35]
    ):
        raise ValueError("Expected the Qwen4-35B-A3B DFlash2 drafter")
    names = tensor_map(cfg["num_hidden_layers"])
    writer = gguf.GGUFWriter(dest, "dflash")
    for key, value in {
        "block_count": cfg["num_hidden_layers"],
        "embedding_length": cfg["hidden_size"],
        "feed_forward_length": cfg["intermediate_size"],
        "attention.head_count": cfg["num_attention_heads"],
        "attention.head_count_kv": cfg["num_key_value_heads"],
        "attention.key_length": cfg["head_dim"],
        "attention.value_length": cfg["head_dim"],
        "attention.sliding_window": cfg["sliding_window"],
        "is_causal": int(cfg["is_causal"]),
        **{k: df[k] for k in ("block_size", "mask_token_id", "selector_top_k", "selector_rank",
                              "conv_kernel_size", "conv_group_size")},
    }.items():
        writer.add_uint32("dflash." + key, value)
    writer.add_float32("dflash.rope.freq_base", cfg["rope_theta"])
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
    writer.add_array("dflash.target_layers", df["target_layer_ids"])
    with safe_open(src / "model.safetensors", framework="numpy") as f:
        if set(f.keys()) != set(names):
            raise ValueError(f"Unexpected tensor set: {set(f.keys()) ^ set(names)}")
        for old, new in names.items():
            a = f.get_tensor(old)
            if old.endswith("_codebook"):
                # Host gathers read individual rows. Preserve the original BF16 values.
                if a.dtype != ml_dtypes.bfloat16 or a.shape != (cfg["vocab_size"], df["selector_rank"]):
                    raise ValueError(f"Unexpected selector {old}: {a.dtype} {a.shape}")
                writer.add_tensor(new, a.view(np.uint8), raw_dtype=gguf.GGMLQuantizationType.BF16)
            elif a.ndim == 2:
                q = gguf.GGMLQuantizationType.Q8_0
                writer.add_tensor(new, gguf.quantize(a.astype(np.float32), q), raw_dtype=q)
            else:
                writer.add_tensor(new, a.astype(np.float32).reshape(-1))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"Wrote {len(names)} tensors to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing config.json and model.safetensors")
    parser.add_argument("output", type=Path, help="Destination .gguf file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists")
    convert(args.directory, args.output)
