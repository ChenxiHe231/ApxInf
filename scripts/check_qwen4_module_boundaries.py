#!/usr/bin/env python3
"""Enforce the in-development Qwen4 port's declared layer ownership."""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1] / "crates/apxinf-model/src/cuda_qwen4"
allowed = {
    "config.rs": set(),
    "weights.rs": {"config"},
    "loader.rs": {"config", "weights"},
    "hyper_connection.rs": {"config"},
    "ple_lookup.rs": {"config", "loader", "weights"},
    "nvfp4_weights.rs": {"config", "loader"},
    "device_weights.rs": {"config", "loader", "hyper_connection"},
    "gdn.rs": {"config", "loader", "device_weights"},
    "moe.rs": {"config", "loader", "device_weights"},
    "decoder.rs": {"config", "loader", "device_weights", "nvfp4_weights", "hyper_connection",
                   "gdn", "attention", "qsa_indexer", "ple_math", "moe", "state_audit"},
    "ple_math.rs": {"config", "loader", "device_weights"},
    "qsa_indexer.rs": {"config", "loader", "device_weights"},
    "attention.rs": {"config", "loader", "device_weights"},
    "state_audit.rs": {"attention", "qsa_indexer"},
    "model_weights.rs": {"draft_weights", "config", "loader", "device_weights", "decoder", "attention",
                         "qsa_indexer", "hyper_connection", "moe", "ple_lookup"},
    "model.rs": {"config", "decoder", "hyper_connection", "model_weights", "ple_lookup", "state_checkpoint", "state_audit"},
    "rotary.rs": set(),
    "llm.rs": {"config", "model", "model_weights", "rotary", "draft_runtime", "mtp_schedule", "prefix_cache", "state_checkpoint", "sampling_resources", "state_audit"},
    "load.rs": {"config", "llm"},
    "mtp_input.rs": {"config"},
    "draft.rs": {"config", "draft_weights", "mtp_input", "attention", "qsa_indexer",
                 "hyper_connection", "moe", "state_audit"},
    "draft_runtime.rs": {"config", "draft", "draft_weights", "state_audit"},
    "mtp_schedule.rs": set(),
    "draft_weights.rs": {"attention", "hyper_connection", "moe", "qsa_indexer"},
    "prefix_cache.rs": set(),
    "state_checkpoint.rs": set(),
    "sampling_resources.rs": set(),
}
infrastructure = {"llm.rs": {"llm_trait", "profiling", "generation_config"}, "load.rs": {"auto"}}
failures = []
for path in root.glob("*.rs"):
    if path.name == "mod.rs":
        continue
    if path.name not in allowed:
        failures.append(f"{path.name}: declare ownership before adding a family layer")
        continue
    source = path.read_text()
    source = re.sub(r"//[^\n]*", "", source)
    for module in re.findall(r"(?:super|self)::([a-zA-Z_]\w*)::", source):
        if module not in allowed[path.name]:
            failures.append(f"{path.name}: undeclared dependency on {module}")
    if re.search(r"\bunsafe\b|\bextern\s+\"|\bffi::|\bCudaBuffer\b", source):
        failures.append(f"{path.name}: model code must use safe tensor/backend semantics")
    for module in re.findall(r"\bcrate::([a-zA-Z_]\w*)", source):
        if module not in infrastructure.get(path.name, set()):
            failures.append(f"{path.name}: undeclared infrastructure dependency on {module}")
    if re.search(r"\bcrate::\{", source):
        failures.append(f"{path.name}: name infrastructure modules explicitly")
if failures:
    print("\n".join(failures), file=sys.stderr)
    sys.exit(1)
print("Qwen4 module ownership checks passed")
