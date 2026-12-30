# Scaled SiLU GPU reference

These deterministic operator fixtures contain no model data or weights.
Enumerate unsigned 16-bit encodings in ascending order, discard non-finite
values, interpret as FP16 or BF16, and evaluate `torch.nn.functional.silu(x / 4)`
on CUDA. Store the original dtype bytes in that same order, including signed zero.

Source: Torch `2.11.0a0+a6c236b9fd.nv26.03.45895693`, CUDA 13.2,
image `sha256:5b007cd50e065907857db278500dc7a843fcc434c2b350a8d2c80a5d3b336511`.
Regenerate with `generate.py --output DIRECTORY` in that environment.

| File | Finite inputs | SHA256 |
| --- | ---: | --- |
| `fp16.bin` | 63488 | `abe2dde2fb66f64e00f9a5ae25a0d5660152d7b57bffaaa06dc90790e842460a` |
| `bf16.bin` | 65280 | `2752948650e9a45d07c2344d706a3465762c9ffd6c8ed402fae538a0911e9149` |

For input FP16 `-10.8984375`, division by four produces `-2.724609375`.
Original GPU SiLU rounds to `-0.1676025390625`; computing a reciprocal and then
multiplying rounds instead to `-0.167724609375`. The public regression checks
all finite encodings through eager and captured execution, with input and output guards.
