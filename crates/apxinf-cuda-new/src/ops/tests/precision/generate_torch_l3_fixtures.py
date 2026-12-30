#!/usr/bin/env python3
"""Regenerate the checked-in L3 operator precision fixtures with PyTorch.

The reference starts from the exact BF16/FP8 tensors consumed by the L3 API.
It therefore measures GEMM implementation error, not FP32-to-low-precision
quantization error.

Maintenance rule: every new L3 operator must extend this generator, regenerate
torch_l3_fixtures.rs, and add its all-candidates test to precision.rs.
"""

from pathlib import Path
import struct

import torch


M, K, N = 8, 16, 16
BF16_ALPHA, BF16_OUTPUT_SCALE = 0.75, 1.25
FP8_UNIT_ALPHA, FP8_UNIT_OUTPUT_SCALE = 1.0, 1.0
FP8_SCALED_ALPHA, FP8_SCALED_OUTPUT_SCALE = 0.75, 1.25
W8A8_ALPHA, W8A8_OUTPUT_SCALE = 0.5, 1.25


def words(tensor: torch.Tensor) -> list[int]:
    return tensor.contiguous().view(torch.uint16).flatten().tolist()


def bytes_(tensor: torch.Tensor) -> list[int]:
    return tensor.contiguous().view(torch.uint8).flatten().tolist()


def f32_bits(tensor: torch.Tensor) -> list[int]:
    return [struct.unpack("<I", struct.pack("<f", float(x)))[0] for x in tensor.flatten()]


def rust_array(name: str, ty: str, values: list[int], width: int) -> str:
    rows = []
    for offset in range(0, len(values), width):
        chunk = values[offset : offset + width]
        if ty == "u8":
            rendered = ", ".join(f"0x{x:02x}" for x in chunk)
        elif ty == "u16":
            rendered = ", ".join(f"0x{x:04x}" for x in chunk)
        elif ty in ("i32", "i64", "u32"):
            rendered = ", ".join(str(x) for x in chunk)
        else:
            rendered = ", ".join(f"f32::from_bits(0x{x:08x})" for x in chunk)
        rows.append(f"    {rendered},")
    return f"pub(crate) const {name}: &[{ty}] = &[\n" + "\n".join(rows) + "\n];\n"


def finish(projection: torch.Tensor, semantic: str, bias: torch.Tensor | None,
           alpha: float, output_scale: float) -> torch.Tensor:
    if semantic == "gemm":
        result = alpha * projection
    elif semantic == "gemm_bias":
        result = alpha * projection + bias
    elif semantic == "gemm_bias_gelu":
        result = torch.nn.functional.gelu(alpha * projection + bias, approximate="tanh")
    else:
        raise ValueError(f"unsupported L3 semantic: {semantic}")
    return (result / output_scale).to(torch.float32)


def geglu(a: torch.Tensor, b: torch.Tensor, alpha: float,
          output_scale: float) -> torch.Tensor:
    """Evaluate the public B=[B_gate, B_up] contract as two GEMMs."""
    width = b.shape[1] // 2
    gate = alpha * (a @ b[:, :width])
    up = alpha * (a @ b[:, width:])
    return (torch.nn.functional.gelu(gate, approximate="tanh") * up /
            output_scale).to(torch.float32)


def generate_split_geglu() -> None:
    split_values = torch.tensor([-2, -1, -0.5, 0, 0.5, 1, 2, 4], dtype=torch.float32)
    arrays = [rust_array("SPLIT_GEGLU_VALUES", "u8", bytes_(split_values.to(torch.float8_e4m3fn)), 8)]
    for name, alpha, output_scale in [("UNIT", 1.0, 1.0), ("SCALED", 0.75, 1.25)]:
        gate = split_values[:, None] * alpha
        up = split_values[None, :] * alpha
        expected = (torch.nn.functional.gelu(gate, approximate="tanh") * up / output_scale)
        expected = expected.to(torch.float8_e4m3fn).float()
        arrays.append(rust_array(f"SPLIT_GEGLU_{name}", "f32", f32_bits(expected), 8))
    Path(__file__).with_name("torch_split_geglu_fixtures.rs").write_text("\n".join(arrays))


def generate_video_precision() -> None:
    """Fixed single-implementation video primitives, separate from GEMM fixtures."""
    arrays = []
    def add(name, value):
        ty = "u16" if value.dtype == torch.bfloat16 else "f32"
        arrays.append(rust_array(name, ty, words(value) if ty == "u16" else f32_bits(value), 8))
    rgb = torch.arange(256).to(torch.bfloat16) / 127.5 - 1.0
    add("RGB_STAGED", rgb)
    values = ((torch.arange(192) % 7) - 3).reshape(2, 96).to(torch.bfloat16)
    values[0] = 0
    weight = (0.5 + (torch.arange(96) % 3) * 0.25).to(torch.bfloat16)
    add("L2_INPUT", values)
    add("L2_WEIGHT", weight)
    add("L2_OUTPUT", torch.nn.functional.normalize(values, dim=1) * 96**0.5 * weight)
    a = torch.tensor([0.333, -1.25, 3.5, 0.0001], dtype=torch.bfloat16)
    b = torch.tensor([1.75, -0.375, 0.125, 1.001], dtype=torch.bfloat16)
    add("MULTIPLY_A", a); add("MULTIPLY_B", b); add("MULTIPLY_OUTPUT", a * b)
    initial = torch.tensor([16777216., 1., -3., 1e-10], dtype=torch.float32)
    value = torch.tensor([1., 0.25, -0.5, 1e-11], dtype=torch.float32)
    state = initial.double(); previous = torch.zeros_like(state)
    for _ in range(9):
        state = state + (value.double() + 0.25 * previous)
        previous = value.double()
    add("RECURRENCE_INITIAL", initial); add("RECURRENCE_VALUE", value); add("RECURRENCE_OUTPUT", state.float())
    source = torch.arange(33, dtype=torch.float32) - 15
    add("INDEXED_MEAN", source[torch.tensor([[32, 0, 10], [31, 2, 15], [30, 4, 20], [29, 6, 25]])].mean(0))
    volume = torch.arange(36).reshape(3, 2, 3, 2).to(torch.bfloat16)
    add("UNFOLD_INPUT", volume[1:]); add("UNFOLD_HISTORY", volume[:1])
    padded = torch.nn.functional.pad(volume.permute(3, 0, 1, 2)[None], (0, 1, 1, 0, 0, 0))
    windows = padded.unfold(2, 3, 1).unfold(3, 2, 1).unfold(4, 2, 1)
    add("UNFOLD_OUTPUT", windows.permute(0, 2, 3, 4, 5, 6, 7, 1).contiguous())
    Path(__file__).with_name("torch_video_fixtures.rs").write_text(
        "// @generated by generate_torch_l3_fixtures.py:generate_video_precision\n"
        f"// PyTorch {torch.__version__}; exact low-precision operands, CPU reference.\n\n" + "\n".join(arrays))


def generate_channel_update() -> list[str]:
    """Public staged BF16 expression; no kernel packing or reduction layout."""
    generator = torch.Generator(device="cpu").manual_seed(0xC4A1_2026)
    arrays = []
    for cols in [3, 96, 192, 384]:
        prefix = f"CHANNEL_UPDATE_{cols}"
        x = (torch.randn((3, cols), generator=generator) * 0.75).bfloat16()
        residual = (torch.randn((3, cols), generator=generator) * 0.25).bfloat16()
        bias = (torch.randn(cols, generator=generator) * 0.125).bfloat16()
        weight = (torch.randn(cols, generator=generator) * 0.5 + 0.75).bfloat16()
        x[0] = 0
        residual[0] = 0
        x[1] *= 2**-20
        residual[1] *= 2**-20
        for name, value in [("INPUT", x), ("RESIDUAL", residual), ("BIAS", bias), ("WEIGHT", weight)]:
            arrays.append(rust_array(f"{prefix}_{name}", "u16", words(value), 8))
        for mode in range(4):
            hidden = x
            if mode & 1:
                hidden = (hidden.float() + bias.float()).bfloat16()
            if mode & 2:
                hidden = (hidden.float() + residual.float()).bfloat16()
            arrays.append(rust_array(f"{prefix}_HIDDEN_{mode}", "f32", f32_bits(hidden.float()), 4))
            for index, eps in enumerate([1e-12, 0.5]):
                norm = torch.linalg.vector_norm(hidden.float(), dim=1, keepdim=True).bfloat16()
                denominator = norm.float().clamp_min(eps).bfloat16()
                normalized = (hidden.float() / denominator.float()).bfloat16()
                normalized = (normalized.float() * cols**0.5).bfloat16()
                normalized = (normalized.float() * weight.float()).bfloat16()
                expected = torch.nn.functional.silu(normalized.float()).bfloat16().float()
                arrays.append(rust_array(f"{prefix}_OUTPUT_{mode}_{index}", "f32", f32_bits(expected), 4))
    return arrays


def generate_plain_rms():
    generator = torch.Generator().manual_seed(0x5eed_c0de)
    original = torch.randn((5, 128), generator=generator)
    original[0].zero_()
    original[1] *= 1e-3
    original[2] *= 8
    weight = torch.randn((128,), generator=generator) * 0.75
    arrays = []
    for name, dtype in [("F16", torch.float16), ("BF16", torch.bfloat16)]:
        x, w = original.to(dtype), weight.to(dtype)
        prefix = f"PLAIN_RMS_{name}"
        arrays.append(rust_array(prefix + "_INPUT", "u16", words(x), 8))
        arrays.append(rust_array(prefix + "_WEIGHT", "u16", words(w), 8))
        for index, eps in enumerate([1e-6, 0.125]):
            # Public RMS meaning, starting from exact stored typed inputs.
            xf, wf = x.float(), w.float()
            expected = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * wf
            arrays.append(rust_array(prefix + f"_OUTPUT_{index}", "f32", f32_bits(expected), 4))
    return arrays


def generate_gdn_sigmoid() -> list[str]:
    # Independent eager Torch formula including both source-dtype round points.
    x = ((torch.arange(256, dtype=torch.float32) * 13 % 83) - 41) / 11
    z = ((torch.arange(256, dtype=torch.float32) * 7 % 41) - 20) / 2
    w = ((torch.arange(128, dtype=torch.float32) * 3 % 37) - 12) / 13
    result = []
    for label, dtype in [("BF16", torch.bfloat16), ("F16", torch.float16)]:
        inp, gate, weight = x.to(dtype).reshape(1, 2, 128), z.to(dtype).reshape(1, 2, 128), w.to(dtype)
        normalized = inp.float() * torch.rsqrt(inp.float().square().mean(-1, keepdim=True) + 1e-6)
        affine = weight * normalized.to(dtype)
        out = (affine * torch.sigmoid(gate.float())).to(dtype)
        for suffix, value in [("INPUT", inp), ("GATE", gate), ("WEIGHT", weight), ("OUTPUT", out)]:
            result.append(rust_array(f"GDN_SIGMOID_{label}_{suffix}", "u16", words(value), 8))
    return result


def generate_grouped_mixer() -> list[str]:
    x = (((torch.arange(256).float() * 13) % 89) - 44).reshape(2, 4, 32) / 7
    gamma = torch.linspace(-.45, .65, 128).reshape(4, 32)
    logits = (((torch.arange(256).float() * 7) % 43) - 21).reshape_as(x) / 3
    down = torch.linspace(-7, 7, 32).reshape(2, 16)
    injection_logits = torch.linspace(-9, 9, 8).reshape(2, 4)
    result = []
    for label, dtype in [("BF16", torch.bfloat16), ("F16", torch.float16)]:
        inp, gamma_dt, gate = x.to(dtype), gamma.to(dtype), logits.to(dtype)
        norm = (inp.float() * torch.rsqrt(inp.float().square().mean(-1, keepdim=True) + 1e-6)
                * (1 + gamma_dt.float())).to(dtype)
        down_dt, injection_dt = down.to(dtype), injection_logits.to(dtype)
        act = torch.nn.functional.silu(down_dt / 4)
        mixed = (torch.sigmoid(gate) * norm).mean(-2)
        injection = 2 * torch.sigmoid(injection_dt / 4)
        written = inp + mixed.unsqueeze(-2) * injection.unsqueeze(-1)
        for suffix, value in [("INPUT", inp), ("GAMMA", gamma_dt), ("LOGITS", gate),
                              ("DOWN", down_dt), ("INJECTION_LOGITS", injection_dt),
                              ("NORM", norm), ("ACTIVATION", act), ("MIXED", mixed),
                              ("INJECTION", injection), ("WRITTEN", written)]:
            result.append(rust_array(f"GROUPED_{label}_{suffix}", "u16", words(value), 8))
    return result


def generate_ngram_hash() -> list[str]:
    # I64 products deliberately exceed float64's exact-integer range.
    tokens = torch.tensor([5, 1, 5, 2, 3, 4, 5, 0, 127, 5, 6, 7, 8], dtype=torch.long)
    previous = torch.tensor([5, 5], dtype=torch.long)
    multipliers = torch.tensor([(1 << 53) + 1, 17, 31], dtype=torch.long)
    vocabs = torch.tensor([101, 103], dtype=torch.long)
    offsets = torch.tensor([0, 101], dtype=torch.long)
    history = torch.cat([previous, tokens])
    indices = []
    proposals = []
    for t in range(tokens.numel()):
        pos = t + 2
        shifted = [history[pos]]
        for shift in (1, 2):
            crossed = torch.any(history[pos-shift+1:pos] == 5)
            shifted.append(torch.tensor(5) if crossed else history[pos-shift])
        mixed = shifted[0] * multipliers[0]
        row = []
        for order in (2, 3):
            mixed = torch.bitwise_xor(mixed, shifted[order-1] * multipliers[order-1])
            row.append(mixed.remainder(vocabs[order-2]) + offsets[order-2])
        indices.append(torch.stack(row))
        proposals.append(history[pos-1:pos+1])
    return [rust_array("NGRAM_"+name, ty, value.flatten().tolist(), 8)
            for name, ty, value in [("TOKENS", "i32", tokens), ("PREVIOUS", "i32", previous),
                                   ("MULTIPLIERS", "i64", multipliers), ("VOCABS", "i64", vocabs),
                                   ("OFFSETS", "i64", offsets), ("INDICES", "i32", torch.stack(indices)),
                                   ("HISTORY", "i32", torch.stack(proposals))]]


def generate_fp8_embedding() -> list[str]:
    table = torch.tensor([i for i in range(256) if i not in (127, 255)], dtype=torch.uint8)
    ids = torch.tensor(list(range(254)) + [30, 30, -1, 254], dtype=torch.long)
    scale = struct.unpack("<f", struct.pack("<f", 0.000173498))[0]
    arrays = [rust_array("FP8_EMBEDDING_TABLE", "u8", table.tolist(), 8),
              rust_array("FP8_EMBEDDING_IDS", "i32", ids.tolist(), 8)]
    decoded = table.view(torch.float8_e4m3fn).float()
    valid = (ids >= 0) & (ids < table.numel())
    for label, dtype in [("BF16", torch.bfloat16), ("F16", torch.float16)]:
        out = torch.zeros(ids.numel(), dtype=dtype)
        out[valid] = (decoded[ids[valid]] * scale).to(dtype)
        arrays.append(rust_array(f"FP8_EMBEDDING_{label}", "u16", words(out), 8))
    return arrays


def generate_dilated_gate() -> list[str]:
    arrays = []
    for label, dtype in [("BF16", torch.bfloat16), ("F16", torch.float16)]:
        key = torch.linspace(-2, 2, 5 * 2 * 4).reshape(5, 2, 4).to(dtype)
        query = torch.flip(key, dims=[-1])
        key[0, 0] = 0
        key[0, 1] = 2 ** -24
        query[0, 1] = 1
        value = torch.linspace(-1, 1, 5 * 4).reshape(5, 4).to(dtype)
        gate = (key * query).sum(dim=-1, keepdim=True) / (4 ** .5)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = torch.sigmoid(gate) * value.unsqueeze(-2)
        x = torch.linspace(-1.5, 1.5, 5 * 7).reshape(5, 7).to(dtype)
        history = torch.linspace(.75, -.75, 9 * 7).reshape(9, 7).to(dtype)
        weight = torch.linspace(-.25, .25, 7 * 4).reshape(7, 4).to(dtype)
        joined = torch.cat([history, x], dim=0).T.unsqueeze(0)
        conv = torch.nn.functional.conv1d(joined, weight.unsqueeze(1), groups=7, dilation=3)
        conv = torch.nn.functional.silu(conv).squeeze(0).T.contiguous()
        for name, data in [("KEY", key), ("QUERY", query), ("VALUE", value), ("GATED", gated),
                           ("INPUT", x), ("HISTORY", history), ("WEIGHT", weight), ("CONV", conv)]:
            arrays.append(rust_array(f"DILATED_GATE_{label}_{name}", "u16", words(data), 8))
    return arrays


def generate_block_indexer() -> list[str]:
    arrays = []
    t, past, capacity = 3, 3, 8
    projection = ((torch.arange(6 * 640).remainder(17).float() - 8) / 8).reshape(6, 640)
    q_gamma = (torch.arange(128).remainder(7).float() - 3) / 16
    k_gamma = (torch.arange(128).remainder(5).float() - 2) / 8
    angle = torch.arange(capacity).float()[:, None] / 10000000 ** (torch.arange(32).float()[None, :] / 32)
    table = torch.cat([angle.cos(), angle.sin()], dim=-1)
    arrays.append(rust_array("BLOCK_INDEXER_ROPE", "f32", f32_bits(table), 4))
    for label, dt in [("BF16", torch.bfloat16), ("F16", torch.float16)]:
        x = projection.to(dt)
        def norm(value, gamma):
            fp = value.float()
            return (fp * torch.rsqrt(fp.square().mean(-1, keepdim=True) + 1e-6) * (1 + gamma.to(dt).float())).to(dt)
        def rotary(value, positions):
            cos = torch.cat([table[positions, :32], table[positions, :32]], dim=-1).to(dt)
            sin = torch.cat([table[positions, 32:], table[positions, 32:]], dim=-1).to(dt)
            rope = value[..., :64]
            rotated = torch.cat([-rope[..., 32:], rope[..., :32]], dim=-1)
            return torch.cat([rope * cos[:, None, :] + rotated * sin[:, None, :], value[..., 64:]], dim=-1)
        query = rotary(norm(x[past:past+t, :512].reshape(t, 4, 128), q_gamma), torch.arange(past, past+t))
        mean = x[:4, 512:].float().mean(dim=0, keepdim=True).to(dt)
        compressed = rotary(norm(mean, k_gamma).unsqueeze(1), torch.tensor([0])).squeeze(1)
        arrays.append(rust_array(f"BLOCK_INDEXER_{label}_QUERY", "u16", words(query), 8))
        arrays.append(rust_array(f"BLOCK_INDEXER_{label}_COMPRESSED", "u16", words(compressed), 8))
    return arrays


def generate_block_selection() -> list[str]:
    """Four queries spanning the first sparse selection and tail boundary."""
    rows, blocks = 4, 518
    def values(count, salt):
        i = torch.arange(count, dtype=torch.int64)
        return ((((i * 1664525 + salt) & 0xffffffff) >> 17) % 7 - 3).float()/16
    q = values(rows * 512, 1013904223).reshape(rows, 4, 128)
    k = values(blocks * 128, 69069).reshape(blocks, 128)
    scores = (q @ k.T).relu().sum(1)/(128**0.5)
    visible = (2051 + 1 + torch.arange(rows) + 1)//4
    scores.masked_fill_(torch.arange(blocks)[None] >= visible[:, None], float('-inf'))
    groups = scores.sort(dim=-1, descending=True, stable=True).indices[:, :512]
    groups = groups.sort(dim=-1).values
    return [rust_array('BLOCK_SELECT_SCORES', 'f32', f32_bits(scores), 8),
            rust_array('BLOCK_SELECT_GROUPS', 'i32', groups.flatten().tolist(), 16)]


def generate_paged_qkv() -> list[str]:
    arrays = []
    x = ((torch.arange(256) % 17).float()-8)/8
    qg = ((torch.arange(256) % 7).float()-3)/16
    kg = ((torch.arange(256) % 5).float()-2)/8
    k = (((torch.arange(3*2*256) * 5) % 19).float()-9).reshape(3,2,256)/8
    for dtype, name in [(torch.bfloat16, 'BF16'), (torch.float16, 'F16')]:
        q = x.to(dtype).float()
        q = (q * torch.rsqrt(q.square().mean(-1, keepdim=True)+1e-6) * (1+qg.to(dtype).float())).to(dtype)
        key = k.to(dtype).float()
        key = (key * torch.rsqrt(key.square().mean(-1, keepdim=True)+1e-6) * (1+kg.to(dtype).float())).to(dtype)
        outputs = []
        for row, (c,s) in enumerate([(1.,0.),(.75,.5),(.5,-.25)]):
            def rotate(value):
                result = value.clone()
                first = value[..., :64]
                rotated = torch.cat([-first[...,32:], first[...,:32]], -1)
                result[..., :64] = first*c + rotated*s
                return result
            outputs.append(rotate(q))
            key[row] = rotate(key[row])
        arrays.append(rust_array(f'PAGED_QKV_{name}_QUERY_HEAD', 'u16', words(torch.stack(outputs)), 16))
        arrays.append(rust_array(f'PAGED_QKV_{name}_KEY', 'u16', words(key), 16))
    return arrays


def generate_dense_routed_moe():
    """Sparse embedding of a two-feature/two-neuron reference in H2048/I512."""
    arrays = []
    tokens = 4
    ids = torch.tensor([[7, 1, 6, 0, 5, 2, 4, 3], [0, 7, 1, 6, 2, 5, 3, 4],
                        [3, 5, 0, 7, 2, 6, 1, 4], [6, 4, 2, 0, 7, 5, 3, 1]])
    source_gate_up = torch.tensor([
        [[(e+1)/16, -1/8], [1/4, (e-3)/16],
         [-1/8, (e+2)/16], [(e-4)/16, 1/4]] for e in range(8)
    ], dtype=torch.bfloat16)
    source_down = torch.tensor([
        [[(e+1)/8, -1/4], [-1/8, (e+2)/16],
         [1/2, (3-e)/16], [(e-2)/16, -1/2]] for e in range(8)
    ], dtype=torch.bfloat16)
    inputs = torch.tensor([[.75, -.5], [-.25, 1.25], [1.5, .125], [-1., -.75]])
    arrays += [rust_array('DENSE_IDS', 'u32', ids.flatten().tolist(), 8),
               rust_array('DENSE_GATE_UP_SOURCE', 'u16', words(source_gate_up), 8),
               rust_array('DENSE_DOWN_SOURCE', 'u16', words(source_down), 8)]
    for profile, dt in [('BF16', torch.bfloat16), ('FP16', torch.float16)]:
        hidden = inputs.to(dt)
        gate_up, down = source_gate_up.to(dt), source_down.to(dt)
        weights = torch.softmax(torch.arange(32).reshape(4,8).float().remainder(7)/4, dim=-1).to(dt)
        output = torch.zeros(tokens,4,dtype=dt)
        staged = []
        for e in range(8):
            gate, up = torch.nn.functional.linear(hidden,gate_up[e]).chunk(2, dim=-1)
            activated = torch.nn.functional.silu(gate)*up
            projected = torch.nn.functional.linear(activated,down[e])
            slots = (ids==e).nonzero()[:,1]
            weighted = projected*weights[torch.arange(tokens),slots,None]
            output.index_add_(0,torch.arange(tokens),weighted)
            staged.append(weighted)
        # This fixture detects an FP32-accumulating combine as well as profile
        # boundaries; do not replace staged source math by a final cast.
        alternative = torch.stack(staged).float().sum(0).to(dt)
        assert (alternative!=output).any()
        arrays += [rust_array(f'DENSE_{profile}_INPUT','u16',words(hidden),8),
                   rust_array(f'DENSE_{profile}_WEIGHTS','f32',f32_bits(weights.float()),8),
                   rust_array(f'DENSE_{profile}_OUTPUT','u16',words(output),8)]
    return arrays


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    generate_split_geglu()
    generate_video_precision()
    generator = torch.Generator(device="cpu").manual_seed(0x5EED_C0DE)
    raw_a = torch.randn((M, K), generator=generator) * 0.75
    raw_b = torch.randn((K, N), generator=generator) * 0.50
    raw_geglu_b = torch.randn((K, 2 * N), generator=generator) * 0.50
    raw_bias = torch.randn((N,), generator=generator) * 0.25
    w8a8_a = torch.randint(-16, 16, (M, K), generator=generator, dtype=torch.int8)
    w8a8_b = torch.randint(-16, 16, (K, N), generator=generator, dtype=torch.int8)

    bf16_a = raw_a.to(torch.bfloat16)
    bf16_b = raw_b.to(torch.bfloat16)
    bf16_geglu_b = raw_geglu_b.to(torch.bfloat16)
    bf16_bias = raw_bias.to(torch.bfloat16)

    fp8_a = raw_a.to(torch.float8_e4m3fn)
    fp8_b = raw_b.to(torch.float8_e4m3fn)
    fp8_geglu_b = raw_geglu_b.to(torch.float8_e4m3fn)
    fp8_bias = raw_bias.to(torch.float32)
    row_scales = torch.linspace(0.25, 1.125, M, dtype=torch.float32)
    channel_scales = torch.linspace(0.50, 1.4375, N, dtype=torch.float32)

    bf16_projection = bf16_a.float() @ bf16_b.float()
    fp8_projection = fp8_a.float() @ fp8_b.float()
    scaled_projection = (
        fp8_a.float() * row_scales[:, None]
    ) @ (
        fp8_b.float() * channel_scales[None, :]
    )
    w8a8_projection = (
        w8a8_a.float() @ w8a8_b.float()
    ) * row_scales[:, None] * channel_scales[None, :]

    arrays: list[str] = []
    exact = torch.nn.functional.gelu(bf16_projection.to(torch.bfloat16).float(), approximate="none").to(torch.bfloat16).float()
    arrays.append(rust_array("BF16_GELU_EXACT", "f32", f32_bits(exact), 4))
    grid = 1.5 * torch.arange(-2, 3).float()[:, None] * (torch.arange(-2, 3).float()[None, :] / 4)
    grid = torch.nn.functional.gelu(grid.to(torch.bfloat16).float(), approximate="none").to(torch.bfloat16).float()
    arrays.append(rust_array("BF16_GELU_EXACT_GRID", "f32", f32_bits(grid), 5))
    arrays.append(rust_array("BF16_A", "u16", words(bf16_a), K))
    arrays.append(rust_array("BF16_B", "u16", words(bf16_b), N))
    arrays.append(rust_array("BF16_GEGLU_B", "u16", words(bf16_geglu_b), 2 * N))
    arrays.append(rust_array("BF16_BIAS", "u16", words(bf16_bias), N))
    arrays.append(rust_array("FP8_A", "u8", bytes_(fp8_a), K))
    arrays.append(rust_array("FP8_B", "u8", bytes_(fp8_b), N))
    arrays.append(rust_array("FP8_GEGLU_B", "u8", bytes_(fp8_geglu_b), 2 * N))
    arrays.append(rust_array("W8A8_A", "u8", bytes_(w8a8_a), K))
    arrays.append(rust_array("W8A8_B", "u8", bytes_(w8a8_b), N))
    arrays.append(rust_array("FP8_BIAS", "f32", f32_bits(fp8_bias), 4))
    arrays.append(rust_array("ROW_SCALES", "f32", f32_bits(row_scales), 4))
    arrays.append(rust_array("CHANNEL_SCALES", "f32", f32_bits(channel_scales), 4))

    for prefix, projection, bias, alpha, output_scale, semantics in [
        ("BF16", bf16_projection, bf16_bias.float(), BF16_ALPHA, BF16_OUTPUT_SCALE,
         ["gemm", "gemm_bias", "gemm_bias_gelu"]),
        ("FP8_UNIT", fp8_projection, fp8_bias, FP8_UNIT_ALPHA, FP8_UNIT_OUTPUT_SCALE,
         ["gemm"]),
        ("FP8_SCALED", scaled_projection, fp8_bias, FP8_SCALED_ALPHA,
         FP8_SCALED_OUTPUT_SCALE, ["gemm", "gemm_bias", "gemm_bias_gelu"]),
    ]:
        for semantic in semantics:
            expected = finish(projection, semantic, bias, alpha, output_scale)
            arrays.append(rust_array(f"{prefix}_{semantic.upper()}", "f32", f32_bits(expected), 4))

    for prefix, a, b, alpha, output_scale in [
        ("BF16", bf16_a.float(), bf16_geglu_b.float(), BF16_ALPHA, BF16_OUTPUT_SCALE),
        ("FP8_UNIT", fp8_a.float(), fp8_geglu_b.float(), FP8_UNIT_ALPHA,
         FP8_UNIT_OUTPUT_SCALE),
    ]:
        expected = geglu(a, b, alpha, output_scale)
        arrays.append(rust_array(f"{prefix}_GEMM_GEGLU", "f32", f32_bits(expected), 4))

    for semantic in ["gemm", "gemm_bias"]:
        expected = finish(
            w8a8_projection, semantic, bf16_bias.float(),
            W8A8_ALPHA, W8A8_OUTPUT_SCALE,
        )
        arrays.append(rust_array(f"W8A8_{semantic.upper()}", "f32", f32_bits(expected), 4))

    arrays.extend(generate_channel_update())
    arrays.extend(generate_plain_rms())
    arrays.extend(generate_gdn_sigmoid())
    arrays.extend(generate_grouped_mixer())
    arrays.extend(generate_ngram_hash())
    arrays.extend(generate_fp8_embedding())
    arrays.extend(generate_dilated_gate())
    arrays.extend(generate_block_indexer())
    arrays.extend(generate_block_selection())
    arrays.extend(generate_paged_qkv())
    arrays.extend(generate_dense_routed_moe())

    destination = Path(__file__).with_name("torch_l3_fixtures.rs")
    destination.write_text(
        "// @generated by generate_torch_l3_fixtures.py\n"
        "// Every new L3 operator must add its fixed inputs and final Torch outputs here\n"
        "// by extending and rerunning the generator; do not hand-edit numeric fixtures.\n"
        f"// PyTorch {torch.__version__}; seed=0x5eed_c0de.\n\n"
        f"pub(crate) const M: usize = {M};\n"
        f"pub(crate) const K: usize = {K};\n"
        f"pub(crate) const N: usize = {N};\n"
        f"pub(crate) const BF16_ALPHA: f32 = {BF16_ALPHA};\n"
        f"pub(crate) const BF16_OUTPUT_SCALE: f32 = {BF16_OUTPUT_SCALE};\n"
        f"pub(crate) const FP8_UNIT_ALPHA: f32 = {FP8_UNIT_ALPHA};\n"
        f"pub(crate) const FP8_UNIT_OUTPUT_SCALE: f32 = {FP8_UNIT_OUTPUT_SCALE};\n"
        f"pub(crate) const FP8_SCALED_ALPHA: f32 = {FP8_SCALED_ALPHA};\n"
        f"pub(crate) const FP8_SCALED_OUTPUT_SCALE: f32 = {FP8_SCALED_OUTPUT_SCALE};\n\n"
        f"pub(crate) const W8A8_ALPHA: f32 = {W8A8_ALPHA};\n"
        f"pub(crate) const W8A8_OUTPUT_SCALE: f32 = {W8A8_OUTPUT_SCALE};\n\n"
        + "\n".join(arrays)
    )


if __name__ == "__main__":
    main()
