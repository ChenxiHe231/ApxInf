#!/usr/bin/env python3
"""Launch the validated Qwen AIOS native-FP8 profile, rejecting mismatches.

Verifies the recipe files, native build, checkpoint configuration and the actual
CUDA/cuBLAS/device compatibility domain before loading model weights. Sampling
continues to come from the checkpoint and individual requests.
"""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
from pathlib import Path


def contains(path, needle):
    tail = b""
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            if needle in tail + chunk:
                return True
            tail = chunk[-len(needle):]
    return False


def hardware(server, env):
    # Resolve the same shared libraries as this executable, including its RUNPATH.
    listing = subprocess.check_output(["ldd", str(server)], text=True, env=env)
    paths = {}
    for line in listing.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == "=>" and fields[2].startswith("/"):
            for name in ("libcudart.so", "libcublasLt.so"):
                if fields[0].startswith(name):
                    paths[name] = fields[2]
    cuda = ctypes.CDLL(paths["libcudart.so"])
    lt = ctypes.CDLL(paths["libcublasLt.so"])
    values = {}
    for name in ("cudaRuntimeGetVersion", "cudaDriverGetVersion"):
        fn = getattr(cuda, name)
        fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
        fn.restype = ctypes.c_int
        value = ctypes.c_int()
        if fn(ctypes.byref(value)):
            raise RuntimeError(f"{name} failed")
        values[name] = value.value // 10
    fn = cuda.cudaDeviceGetAttribute
    fn.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
    fn.restype = ctypes.c_int
    for name, attribute in (("major", 75), ("minor", 76), ("sms", 16)):
        value = ctypes.c_int()
        if fn(ctypes.byref(value), attribute, 0):
            raise RuntimeError(f"cannot query CUDA device 0 {name}")
        values[name] = value.value
    lt.cublasLtGetVersion.restype = ctypes.c_size_t
    return {"cc": values["major"] * 10 + values["minor"],
            "sms": values["sms"], "cuda": values["cudaRuntimeGetVersion"],
            "driver": values["cudaDriverGetVersion"],
            "cublaslt": lt.cublasLtGetVersion()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--recipe-dir", type=Path, default=Path(__file__).resolve().parents[1]
                        / "configs/tuning/nvidia/thor-sm110/cuda13.2-cublas13.4/aios-dynamic-fp8-kv-64k")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--diagnostic-reports", action="store_true")
    args = parser.parse_args()
    server = args.server.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    bank = args.recipe_dir.resolve(strict=True)
    if not os.access(server, os.X_OK):
        raise ValueError("server must be executable")
    manifest = json.loads((bank / "manifest.json").read_text())
    if not manifest.get("native_fp8_coverage_accepted"):
        raise ValueError("recipe bundle has no accepted native FP8 shape coverage")
    if not contains(server, manifest["native_build_id"].encode()):
        raise ValueError("server native build does not match this recipe bundle")
    names = {p.name for p in bank.iterdir() if p.suffix == ".recipe"
             or p.name.endswith("-v1.txt")}
    if names != set(manifest["files"]):
        raise ValueError("recipe/index file set differs from the validated bundle")
    for name, expected in manifest["files"].items():
        if hashlib.sha256((bank / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"recipe/index checksum mismatch: {name}")
    expected_config = manifest["checkpoint_config_sha256"]
    if hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest() != expected_config:
        raise ValueError("checkpoint configuration is outside this validated profile")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("APXINF_", "EDGELLM_", "NVFP4_"))
           and key not in ("LD_PRELOAD", "CUDA_LAUNCH_BLOCKING")}
    env.update(manifest["serving_environment"])
    actual = hardware(server, env)
    if actual != manifest["runtime_compatibility"]:
        raise ValueError(f"runtime compatibility mismatch: {actual}; "
                         f"expected {manifest['runtime_compatibility']}")
    print(json.dumps({"native_fp8_profile_verified": True,
                      "recipes": manifest["recipe_files"], "runtime": actual,
                      "tuning_dir": str(bank), "check_only": args.check_only}), flush=True)
    if args.check_only:
        return 0
    if args.diagnostic_reports:
        env.update(APXINF_GEMM_REPORT="1", APXINF_ATTENTION_REPORT="1")
    command = [str(server), "serve", "--model", str(checkpoint),
               "--model-name", "qwen3_5_moe", "--served-model-name", "qwen3.6-35b-a3b",
               "--device", "cuda:0", "--dtype", "bf16",
               "--qwen35-moe-activation", "nvfp4", "--qwen35-kv-cache", "fp8_dynamic",
               "--host", args.host, "--port", str(args.port), "--queue-capacity", "16",
               "--max-input-tokens", "65536", "--max-output-tokens", "4096",
               "--enable-context-reuse", "--tuning-dir", str(bank)]
    os.execve(server, command, env)


if __name__ == "__main__":
    raise SystemExit(main())
