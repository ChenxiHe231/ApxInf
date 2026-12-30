# Source-order normalized top-8 routing goldens

Each `.bin` contains `[1024,8]` little-endian FP32 weights from original
Torch GPU `softmax(dtype=float32)`, `topk(8)` and selected-weight
normalization. Inputs are synthetic arithmetic values constructed by
`generate.py` and the Rust regression; no checkpoint or model outputs are
included. Expected expert IDs follow the deterministic formula in the test.
All synthetic selected logits are separated, so original GPU IDs and weights
are verified directly, without replacing tie selection or reduction math.

Generated on Thor-1 using Torch 2.11.0a0 NV26.03 image
`sha256:5b007cd50e065907857db278500dc7a843fcc434c2b350a8d2c80a5d3b336511`.
`metadata.json` records input and golden hashes. Run `generate.py` in that
GPU environment with `ROUTER_FIXTURE_OUTPUT` set to the destination directory.

The regression also checks the API's explicit lower-ID tie policy using
uniform logits, Graph replays after input changes, read-only inputs, output
guards, and rejected geometry/normalization. This primitive evidence does not
certify an entire model or claim PyTorch's arbitrary equal-value slot order.
