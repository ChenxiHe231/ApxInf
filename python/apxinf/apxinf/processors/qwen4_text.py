"""Pinned Qwen4 segmented text encoding at the application input boundary.

Requires Python3.10+ and tiktoken. Model tensors and generation stay in the
native model runtime. The compatibility Jinja template is never used here.
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ENCODER_SHA256 = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
RANKS_SHA256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
CONFIG_SHA256 = "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"
COMPAT_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _read_exact(directory: Path, name: str, sha256: str) -> bytes:
    data = (directory / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"Qwen4 text profile requires the pinned checkpoint {name}")
    return data


class Qwen4TextProtocol:
    """Original protocol segments plus its original tiktoken BPE vocabulary."""

    def __init__(self, model_dir: str | Path):
        import tiktoken

        directory = Path(model_dir)
        encoder_bytes = _read_exact(directory, "encoding_qwen4.py", ENCODER_SHA256)
        rank_bytes = _read_exact(directory, "tiktoken.model", RANKS_SHA256)
        config = json.loads(_read_exact(directory, "tokenizer_config.json", CONFIG_SHA256))
        ranks = {
            base64.b64decode(token): int(rank)
            for token, rank in (line.split() for line in rank_bytes.splitlines() if line)
        }
        if len(ranks) != 248044 or set(ranks.values()) != set(range(248044)):
            raise ValueError("invalid Qwen4 base-token ranks")
        known = {
            int(index): token["content"]
            for index, token in config["added_tokens_decoder"].items()
        }
        special = {
            known.get(index, f"<|reserved_token_{index}|>"): index
            for index in range(248044, 248320)
        }
        self.model = tiktoken.Encoding(
            name="qwen4-pinned-text", pat_str=PATTERN,
            mergeable_ranks=ranks, special_tokens=special,
        )
        if self.model.n_vocab != 248320:
            raise ValueError("invalid Qwen4 complete vocabulary")
        # Execute only the verified original encoder bytes, never a remotely
        # resolved module or an unchecked checkpoint-specific Python package.
        name = "_apxinf_pinned_qwen4_chat_encoder"
        spec = importlib.util.spec_from_loader(name, loader=None)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        exec(compile(encoder_bytes, str(directory / "encoding_qwen4.py"), "exec"), module.__dict__)
        self.encoder = module.Qwen4ChatEncoder(self)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def encode_messages(self, messages: list[dict], **options) -> list[int]:
        return self.encoder.render_tokens(messages, **options)


def main() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError("Qwen4 text encoding requires Python3.10+")
    request = json.load(sys.stdin)
    protocol = Qwen4TextProtocol(request["model_dir"])
    # The Rust CLI uses this vocabulary for decoding only. Verify that its
    # token-to-byte mapping belongs to the same pinned protocol profile.
    _read_exact(Path(request["model_dir"]), "tokenizer-compat/tokenizer.json", COMPAT_SHA256)
    options = dict(request.get("options") or {})
    unknown = options.keys() - {
        "tools", "enable_thinking", "reasoning_effort", "preserve_thinking",
    }
    if unknown:
        raise ValueError(f"unsupported Qwen4 chat options: {', '.join(sorted(unknown))}")
    messages = []
    if request.get("system") is not None:
        messages.append({"role": "system", "content": request["system"]})
    messages.append({"role": "user", "content": request["prompt"]})
    tokens = protocol.encode_messages(messages, add_generation_prompt=True, **options)
    json.dump({"token_ids": tokens}, sys.stdout)


if __name__ == "__main__":
    main()
