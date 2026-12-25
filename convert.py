#!/usr/bin/env python3
"""Stream-convert OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic BF16 -> Aila BNB NF4.

Design:
  - Downloads one BF16 safetensors shard at a time (multi-threaded HTTP Range).
  - Quantizes the 513 standard bnb NF4 double-quant tensors with bitsandbytes.
  - Copies the 825 dense tensors verbatim.
  - Skips the 128 PLE ngram shards (reused from the official Aila reference repo).
  - Packs output tensors into <= 1.8 GiB safetensors shards and writes
    model.safetensors.index.json mapped to aila_reference + output shards.
  - Calls upload_chunk callback as soon as each output shard is complete so the
    runner disk never holds more than ~6 GiB.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import os
import struct
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from bitsandbytes.functional import quantize_4bit

HF_SRC = "https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic/resolve/main"
MS_PLE = "https://modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/resolve/master"
SHARD_LIMIT = int(1.8 * 1024**3)  # 1.8 GiB, safely under GitHub Release 2 GiB cap
SUFFIXES = (
    ".absmax", ".nested_absmax", ".nested_quant_map",
    ".quant_map", ".quant_state.bitsandbytes__nf4",
)
NF4_QMAP = torch.tensor([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634,
    0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
    0.7229568362236023, 1.0,
], dtype=torch.float32)


def http_range_download(url: str, dest: Path, size: int, workers: int = 2, chunk: int = 16 * 1024**2) -> None:
    """Gentle HTTP Range download with exponential backoff; Xet CDN rate-limits high concurrency."""
    if dest.exists() and dest.stat().st_size == size:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    ranges = [(s, min(s + chunk - 1, size - 1)) for s in range(0, size, chunk)]

    def fetch(part: tuple[int, int]) -> tuple[int, bytes]:
        s, e = part
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={s}-{e}", "User-Agent": "curl/8"})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    data = resp.read()
                if len(data) != e - s + 1:
                    raise IOError(f"short read {len(data)} != {e - s + 1}")
                return s, data
            except Exception as exc:
                if attempt == 7:
                    raise
                import time
                time.sleep(min(2 ** attempt, 30))
                print(f"  retry {attempt+1} [{s}-{e}]: {exc}", flush=True)

    with open(dest, "wb") as f:
        f.truncate(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for s, data in pool.map(fetch, ranges):
                f.seek(s)
                f.write(data)


def read_safetensors_header(path: Path) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def http_range_download_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return int(resp.headers["Content-Length"])


def http_head_size(url: str) -> int:
    """Resolve size from HEAD, X-Linked-Size, or safetensors header via Range."""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        cl = resp.headers.get("Content-Length")
        if cl:
            return int(cl)
        xl = resp.headers.get("X-Linked-Size")
        if xl:
            return int(xl)
    final_url = resp.geturl()
    req = urllib.request.Request(final_url, headers={"Range": "bytes=0-7", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdr_len = struct.unpack("<Q", resp.read(8))[0]
    req = urllib.request.Request(final_url, headers={"Range": f"bytes=8-{8+hdr_len-1}", "User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        hdr = json.loads(resp.read())
    # safetensors data_offsets end is relative to header end, so total = 8 + hdr_len + max(end)
    max_end = max(v["data_offsets"][1] for v in hdr.values()
                  if isinstance(v, dict) and "data_offsets" in v)
    return 8 + hdr_len + max_end


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def quantize_nf4_double(w: torch.Tensor, name: str) -> dict[str, torch.Tensor]:
    """Produce Aila-compatible standard bnb NF4 double-quant tensors."""
    flat = w.reshape(-1).float().contiguous()
    nf4, qs = quantize_4bit(flat, quant_type="nf4", compress_statistics=True, blocksize=64)
    # bnb quantize_4bit on 1-D float returns shape (numel//2, 1) uint8
    packed = nf4.view(torch.uint8).reshape(-1, 1)
    # Aila 优先从 quant_state JSON 读 nested_blocksize；转储时带上完整 JSON
    # （bnb 的 quantize_4bit 返回 QuantState 对象，这里手工序列化）
    absmax_u8 = qs.absmax.view(torch.uint8).reshape(-1)
    absmax_f = absmax_u8.view(torch.uint8)
    nested_absmax = qs.state2.absmax.float()
    nested_quant_map = qs.state2.code.float()
    nested_offset = float(qs.offset.item()) if isinstance(qs.offset, torch.Tensor) else float(qs.offset or 0.0)
    assert nested_quant_map.numel() == 256, (name, nested_quant_map.numel())
    assert absmax_u8.numel() * 64 == flat.numel(), (name, absmax_u8.numel(), flat.numel())
    qstate = {
        "quant_type": "nf4",
        "blocksize": 64,
        "dtype": "bfloat16",
        "shape": list(w.shape),
        "nested_blocksize": 256,
        "nested_dtype": "float32",
        "nested_offset": nested_offset,
    }
    qs_bytes = torch.tensor(list(json.dumps(qstate).encode()), dtype=torch.uint8)
    return {
        name: packed,
        name + ".absmax": absmax_u8,
        name + ".nested_absmax": nested_absmax,
        name + ".nested_quant_map": nested_quant_map,
        name + ".quant_map": NF4_QMAP.clone(),
        name + ".quant_state.bitsandbytes__nf4": qs_bytes,
    }


class ShardWriter:
    """Accumulates tensors into <= SHARD_LIMIT safetensors files, emits on flush."""

    def __init__(self, out_dir: Path, prefix: str, upload_cb):
        self.out_dir = out_dir
        self.prefix = prefix
        self.upload_cb = upload_cb
        self.buf: dict[str, torch.Tensor] = {}
        self.buf_bytes = 0
        self.shard_idx = 0
        self.weight_map: dict[str, str] = {}
        self.sha_sums: dict[str, str] = {}
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def add(self, tensors: dict[str, torch.Tensor]) -> None:
        for name, t in tensors.items():
            nbytes = t.numel() * t.element_size()
            if self.buf and self.buf_bytes + nbytes > SHARD_LIMIT:
                self.flush()
            self.buf[name] = t
            self.buf_bytes += nbytes

    def flush(self) -> None:
        if not self.buf:
            return
        fname = f"{self.prefix}-{self.shard_idx:02d}-of-UNKNOWN.safetensors"
        path = self.out_dir / fname
        save_file(self.buf, str(path), metadata={"format": "pt"})
        for k in self.buf:
            self.weight_map[k] = fname
        self.upload_cb(path)
        self.sha_sums[fname] = self.upload_cb.sha256(path)
        print(f"  emitted {fname} ({path.stat().st_size / 2**30:.3f} GiB, {len(self.buf)} tensors)", flush=True)
        path.unlink()
        self.buf.clear()
        self.buf_bytes = 0
        self.shard_idx += 1

    def finalize(self) -> tuple[dict[str, str], dict[str, str]]:
        self.flush()
        total = self.shard_idx
        # rename recorded weight_map to final -of-NN names
        for old in sorted(set(self.weight_map.values())):
            src = self.out_dir / old
            if not src.exists():
                continue
            new = old.replace("-of-UNKNOWN", f"-of-{total:02d}")
            dst = self.out_dir / new
            src.rename(dst)
            for k, v in list(self.weight_map.items()):
                if v == old:
                    self.weight_map[k] = new
            if old in self.sha_sums:
                self.sha_sums[new] = self.sha_sums.pop(old)
        return self.weight_map, self.sha_sums


class ReleaseUploader:
    def __init__(self, repo: str, tag: str, tmp: Path):
        self.repo = repo
        self.tag = tag
        self.tmp = tmp
        self.created = False

    def sha256(self, path: Path) -> str:
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for blk in iter(lambda: f.read(16 * 1024**2), b""):
                h.update(blk)
        return h.hexdigest()

    def ensure_release(self) -> None:
        if self.created:
            return
        import subprocess
        cmd = ["gh", "release", "create", self.tag, "--repo", self.repo,
               "--title", f"Aila NF4: Swift-Qwen4-35B-A3B-Uncensored-Heretic",
               "--notes", "Stream-converted from OS-Software BF16; PLE reused from Blackwood416 Aila reference."]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 and "already exists" not in r.stderr:
            raise RuntimeError(f"gh release create failed: {r.stderr}")
        self.created = True

    def __call__(self, path: Path) -> None:
        self.ensure_release()
        import subprocess
        cmd = ["gh", "release", "upload", self.tag, str(path), "--repo", self.repo, "--clobber"]
        for attempt in range(4):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                return
            print(f"  upload retry {attempt+1}: {r.stderr.strip()}", flush=True)
        raise RuntimeError(f"gh release upload failed for {path.name}: {r.stderr}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="1385721/Swift2Aila-NF4")
    ap.add_argument("--tag", default="v1-heretic-aila-nf4")
    ap.add_argument("--work", default="/tmp/swift2aila")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    uploader = ReleaseUploader(args.repo, args.tag, work)

    src_index = get_json(f"{HF_SRC}/model.safetensors.index.json")
    aila_base = get_json(f"{MS_PLE}/model.safetensors.index.json")["weight_map"]
    aila_quant = {k[:-len(".absmax")] for k in aila_base if k.endswith(".absmax")}
    aila_packed = {k for k in aila_quant if "ngram_embedding.shard_" in k}
    aila_std = aila_quant - aila_packed
    src_keys = set(src_index["weight_map"])
    assert src_keys == {k for k in aila_base if not any(k.endswith(s) for s in SUFFIXES)}, "index mismatch"

    print(f"keys={len(src_keys)}  standard_nf4={len(aila_std)}  ple_reuse={len(aila_packed)}  dense={len(src_keys)-len(aila_std)-len(aila_packed)}", flush=True)

    # 1) First: upload PLE shards from official Aila reference (quantized already),
    #    keeping Aila's exact shard names & side tensors.
    ple_shards = sorted({aila_base[k] for k in aila_packed})
    ple_keys = {k for k in aila_base if any(f"ngram_embedding.shard_{s}.weight" in k for s in range(128))}
    print(f"PLE source shards: {len(ple_shards)}, PLE keys: {len(ple_keys)}", flush=True)
    ple_writer = ShardWriter(work, "ple", uploader)
    ple_map: dict[str, str] = {}
    ple_sha: dict[str, str] = {}
    if os.environ.get("SKIP_PLE") == "1":
        # PLE assets already uploaded in a previous run; map their keys to existing filenames
        import subprocess
        out = subprocess.check_output(
            ["gh", "release", "view", args.tag, "--repo", args.repo, "--json", "assets",
             "--jq", ".assets[].name"], text=True)
        ple_files = sorted(x.strip() for x in out.splitlines() if x.startswith("ple-"))
        # Fetch each existing PLE shard once to read its tensor keys, then map every PLE key precisely
        ple_tmp = work / "ple-index"
        ple_tmp.mkdir(exist_ok=True)
        for pf in ple_files:
            p = ple_tmp / pf
            http_range_download(f"https://github.com/{args.repo}/releases/download/{args.tag}/{pf}",
                                p, http_range_download_size(f"https://github.com/{args.repo}/releases/download/{args.tag}/{pf}"),
                                workers=2, chunk=8 * 1024**2)
            hdr = read_safetensors_header(p)
            p.unlink()
            for k in hdr:
                if k in ple_keys:
                    ple_map[k] = pf
        print(f"SKIP_PLE=1: mapped {len(ple_map)} PLE keys across {len(ple_files)} assets", flush=True)
        assert len(ple_map) == len(ple_keys), (len(ple_map), len(ple_keys))
    else:
        for shard in ple_shards:
            url = f"{MS_PLE}/{shard}"
            size = http_head_size(url)
            dst = work / shard
            http_range_download(url, dst, size, workers=args.workers)
            tensors = load_file(str(dst), device="cpu")
            dst.unlink()
            for k, t in tensors.items():
                if k in ple_keys:
                    ple_writer.add({k: t})
            del tensors
            print(f"  PLE extracted from {shard} ({size/2**30:.3f} GiB)", flush=True)
        ple_map, ple_sha = ple_writer.finalize()

    # 2) Stream-convert BF16 source shards
    writer = ShardWriter(work, "part", uploader)
    src_shards = sorted(set(src_index["weight_map"].values()))
    for shard in src_shards:
        url = f"{HF_SRC}/{shard}"
        size = http_head_size(url)
        dst = work / shard
        print(f"downloading {shard} ({size/2**30:.3f} GiB)", flush=True)
        http_range_download(url, dst, size, workers=args.workers)
        tensors = load_file(str(dst), device="cpu")
        dst.unlink()
        for name, t in tensors.items():
            if name in aila_packed:
                continue  # PLE from Aila reference
            if name in aila_std:
                out = quantize_nf4_double(t, name)
            else:
                out = {name: t}
            writer.add(out)
        del tensors
        print(f"  processed {shard}", flush=True)

    wmap, sha = writer.finalize()
    wmap.update(ple_map)
    sha.update(ple_sha)

    # 3) config / index / auxiliary assets
    cfg = get_json(f"{MS_PLE}/config.json")
    aux = ["config.json", "generation_config.json", "tokenizer.json",
           "tokenizer_config.json", "tiktoken.model", "preprocessor_config.json",
           "processor_config.json", "video_preprocessor_config.json"]
    # config 必须带 Aila 的 quantization_config（含 ple_quantization），从参考权取，
    # 其余键与 Heretic 原生 config 相同（已验证仅差 quantization_config 一键）
    cfg = get_json(f"{MS_PLE}/config.json")
    for fname in aux:
        try:
            if fname == "config.json":
                (work / fname).write_text(json.dumps(cfg, indent=2))
            else:
                req = urllib.request.Request(f"{HF_SRC}/{fname}", headers={"User-Agent": "curl/8"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    (work / fname).write_bytes(resp.read())
            uploader(work / fname)
            sha[fname] = uploader.sha256(work / fname)
        except Exception as exc:
            print(f"  skip {fname}: {exc}", flush=True)

    (work / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))
    uploader(work / "model.safetensors.index.json")
    sha["model.safetensors.index.json"] = uploader.sha256(work / "model.safetensors.index.json")

    (work / "SHA256SUMS.txt").write_text("\n".join(f"{v}  {k}" for k, v in sorted(sha.items())) + "\n")
    uploader(work / "SHA256SUMS.txt")
    print(f"DONE: {len(wmap)} keys, {len(sha)} files", flush=True)


if __name__ == "__main__":
    main()
