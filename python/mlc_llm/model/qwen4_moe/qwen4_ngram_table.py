"""Qwen4's n-gram table as a file on disk instead of a model parameter.

The table is 160M rows x 128 (20B values) and a token reads 16 rows of it. As a parameter it
is 11.5 GB of device memory at q4; as a file the model reads through a mapping it costs the
pages a conversation touches, and those are page cache the kernel can take back. Stored
unquantized: disk is not the scarce resource, so the table also loses its quantization error.

A model directory in this layout has
  ngram_table_<k>.bin     4096-byte header + rows x dim values (cpp/support/disk_table.cc)
  mlc-disk-tables.json    what the runtime opens when it loads the model
  mlc-chat-config.json    with model_config.ngram_table_on_disk = true
and no `ngram_embedding_shards` records in tensor-cache.json.

Two ways to get there:

  # from a directory converted the usual way (table inside the params): links the other
  # weights into a new directory, no re-quantization
  python -m mlc_llm.model.qwen4_moe.qwen4_ngram_table --hf <hf snapshot> \
      --src dist/qwen4-35B-A3B-q4f16_1 --out dist/qwen4-35B-A3B-q4f16_1-dt

  # from scratch: QWEN4_NGRAM_ON_DISK=1 for convert_weight and gen_config, then
  python -m mlc_llm.model.qwen4_moe.qwen4_ngram_table --hf <hf snapshot> --out <mlc dir>

Then `mlc_llm compile <mlc dir>` as usual; it follows the flag in mlc-chat-config.json.
"""

import argparse
import json
import os
import shutil
import struct
import time
from pathlib import Path

import numpy as np

from mlc_llm.model.qwen3_5_moe.qwen3_5_moe_loader import HF_LM_PREFIX

from .qwen4_moe_model import Qwen4MoEConfig, ngram_disk_table_key, ngram_head_tables

MANIFEST = "mlc-disk-tables.json"
HEADER_BYTES = 4096
MAGIC = b"MLCDTBL1"
_DL_FLOAT = 2  # DLDataTypeCode::kDLFloat
_TABLE_PARAM = ".ple.ple_embedding.ngram_embedding_shards."


def table_file(ple_index: int) -> str:
    return f"ngram_table_{ple_index}.bin"


def _header(rows: int, dim: int, dtype: str) -> bytes:
    bits = np.dtype(dtype).itemsize * 8
    head = struct.pack("<8sQQII", MAGIC, rows, dim, _DL_FLOAT, bits)
    return head + b"\0" * (HEADER_BYTES - len(head))


def read_header(path: Path):
    """(rows, dim, numpy dtype) of a table file."""
    with open(path, "rb") as f:
        magic, rows, dim, code, bits = struct.unpack("<8sQQII", f.read(32))
    if magic != MAGIC or code != _DL_FLOAT:
        raise ValueError(f"{path} is not a disk table")
    return rows, dim, np.dtype(f"float{bits}")


def write_table(hf_dir: Path, out_file: Path, config: Qwen4MoEConfig, ple_index: int, dtype: str):
    """Stream PLE layer `ple_index`'s row shards from the checkpoint into one table file.

    Returns (rows, dim, max abs cast error). The checkpoint is bf16; every bf16 value in
    fp16's normal range is an fp16 value, so the only loss allowed is rounding below fp16's
    subnormal step (2^-24). Anything larger, or an overflow, raises: the point of leaving the
    table unquantized is that it is the checkpoint's table.
    """
    import torch  # pylint: disable=import-outside-toplevel
    from safetensors import safe_open  # pylint: disable=import-outside-toplevel

    index = hf_dir / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
    else:
        with safe_open(str(hf_dir / "model.safetensors"), "pt") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}  # noqa: SIM118

    layer = config.ple_layer_ids[ple_index] - 1
    _, _, padded = ngram_head_tables(config, ple_index)
    dim = config.ple_embed_dim // ((config.ngram_size - 1) * config.heads_per_ngram)
    torch_dtype = {"float16": torch.float16, "float32": torch.float32}[dtype]

    tmp = out_file.with_suffix(".bin.partial")
    rows, worst, t0 = 0, 0.0, time.time()
    with open(tmp, "wb") as out:
        out.write(_header(padded, dim, dtype))
        # HF concatenates the shards in numeric order (Concatenate(dim=0)).
        for part in range(config.split_ngram_parts):
            name = f"{HF_LM_PREFIX}.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{part}.weight"
            with safe_open(str(hf_dir / weight_map[name]), "pt") as f:
                shard = f.get_tensor(name)
            if shard.ndim != 2 or shard.shape[1] != dim:
                raise ValueError(f"{name}: shape {tuple(shard.shape)}, expected (*, {dim})")
            ref = shard.to(torch.float32)
            cast = ref.to(torch_dtype)
            worst = max(worst, float((cast.to(torch.float32) - ref).abs().max()))
            out.write(cast.numpy().tobytes())
            rows += shard.shape[0]
            if part % 16 == 15 or part == config.split_ngram_parts - 1:
                print(f"  shard {part + 1}/{config.split_ngram_parts}  {rows:,} rows  {time.time() - t0:.0f}s", flush=True)
    if rows != padded:
        tmp.unlink()
        raise ValueError(f"checkpoint has {rows} n-gram rows, the config derives {padded}")
    if not worst <= 2.0**-24:  # also catches inf/nan from an overflowing cast
        tmp.unlink()
        raise ValueError(f"cast to {dtype} loses more than subnormal rounding (max abs error {worst:g})")
    os.replace(tmp, out_file)
    return padded, dim, worst


def _strip_table_params(src: Path, dst: Path, table_values: int):
    """Link `src`'s weights into `dst` without the table's records."""
    cache = json.loads((src / "tensor-cache.json").read_text())
    kept_files, dropped_bytes, dropped_records = [], 0, 0
    for entry in cache["records"]:
        keep = [r for r in entry["records"] if _TABLE_PARAM not in r["name"]]
        gone = len(entry["records"]) - len(keep)
        dropped_records += gone
        dropped_bytes += sum(r["nbytes"] for r in entry["records"] if _TABLE_PARAM in r["name"])
        if not keep:
            continue
        # A file holding both kinds keeps its bytes; only the index forgets the table records.
        kept_files.append({**entry, "records": keep})
        target = dst / entry["dataPath"]
        if not target.exists():
            try:
                os.link(src / entry["dataPath"], target)
            except OSError:
                shutil.copy2(src / entry["dataPath"], target)
    if dropped_records == 0:
        raise ValueError(f"{src} has no n-gram table params to strip")
    meta = cache["metadata"]
    values = meta["ParamBytes"] * 8 / meta["BitsPerParam"] - table_values
    param_bytes = meta["ParamBytes"] - dropped_bytes
    cache["metadata"] = {
        "ParamSize": meta["ParamSize"] - dropped_records,
        "ParamBytes": param_bytes,
        "BitsPerParam": param_bytes * 8 / values,
    }
    cache["records"] = kept_files
    (dst / "tensor-cache.json").write_text(json.dumps(cache, indent=2))
    return dropped_records, dropped_bytes


def export(hf_dir: Path, out: Path, src: Path = None):
    """Put `out` into the on-disk-table layout (see module docstring)."""
    out.mkdir(parents=True, exist_ok=True)
    if src is not None:
        for item in src.iterdir():
            skip = item.name.startswith(("params_shard_", "tensor-cache")) or item.suffix in (".so", ".log")
            if item.is_file() and not skip:
                shutil.copy2(item, out / item.name)
    chat = json.loads((out / "mlc-chat-config.json").read_text())
    config = Qwen4MoEConfig.from_dict({**chat["model_config"], "ngram_table_on_disk": True})
    if not config.ple_layer_ids:
        raise ValueError("this model has no PLE layer, so no n-gram table")
    # The table's dtype is the dtype the compiled model computes in.
    from mlc_llm.quantization import QUANTIZATION  # pylint: disable=import-outside-toplevel

    dtype = QUANTIZATION[chat["quantization"]].model_dtype
    tables, table_values = [], 0
    for ple_index in range(len(config.ple_layer_ids)):
        path = out / table_file(ple_index)
        print(f"writing {path} ({dtype})")
        rows, dim, worst = write_table(hf_dir, path, config, ple_index, dtype)
        print(f"  {rows:,} rows x {dim}, max abs cast error {worst:g}")
        table_values += rows * dim
        tables.append(
            {"key": ngram_disk_table_key(ple_index), "file": path.name, "rows": rows, "dim": dim, "dtype": dtype}
        )
    if src is not None:
        n, nbytes = _strip_table_params(src, out, table_values)
        print(f"dropped {n} table params ({nbytes / 1e9:.2f} GB) from the weight index")
    else:
        cache = json.loads((out / "tensor-cache.json").read_text())
        if any(_TABLE_PARAM in r["name"] for e in cache["records"] for r in e["records"]):
            raise ValueError(
                f"{out} still holds the table as params: convert with QWEN4_NGRAM_ON_DISK=1, or pass --src"
            )
    chat["model_config"]["ngram_table_on_disk"] = True
    (out / "mlc-chat-config.json").write_text(json.dumps(chat, indent=2))
    (out / MANIFEST).write_text(json.dumps({"tables": tables}, indent=2))
    print(f"wrote {out / MANIFEST}")


def open_for_model(model_dir) -> int:
    """Open a model directory's tables in this process, for code that drives the VM itself.

    The serving engine does this on load; returns the number of tables opened.
    """
    import tvm  # pylint: disable=import-outside-toplevel

    import mlc_llm  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import

    return int(tvm.get_global_func("mlc.disk_table.open_for_model")(str(model_dir)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", required=True, type=Path, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, type=Path, help="MLC model directory to write")
    ap.add_argument("--src", type=Path, default=None, help="MLC directory that holds the table as params")
    args = ap.parse_args()
    export(args.hf, args.out, args.src)


if __name__ == "__main__":
    main()
