# GDN sigmoid RMSNorm source fixtures

Two 128-channel rows from the pinned Qwen4 checkpoint's isolated layer 13.
Each profile stores input, gate, gamma and expected output as little-endian
16-bit values (256 bytes each). `manifest.json` records their hashes, source
revision and exact FP32 sigmoid module. FP16 is evaluated independently after
converting the same captured inputs and source gamma to FP16.

The original source module must reproduce the full captured BF16 row before
export. The previous native implementation differs in two BF16 values and one
FP16 value per repeated row. Contiguous-four variance reduction plus explicit
FP32 sigmoid multiplication reproduces both fixtures exactly.
