"""Regenerate deterministic chunk64 fixtures with the pinned original GPU helper.

Use the recorded Torch container and unmodified Transformers source on PYTHONPATH.
No checkpoint weights or ApxInf operators are imported. Output must be a new folder.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce"


def main():
    import torch
    import transformers
    from transformers.models.qwen4_moe import modeling_qwen4_moe as source

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert transformers.__version__ == "5.27.1"
    assert hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest() == SOURCE_SHA256
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = []

    def raw(tensor):
        return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()

    # Integer arithmetic and powers of two make CPU input construction exact.
    # Q/K have two head patterns; each pair feeds four repeating V/state heads.
    tokens = 129
    q = torch.tensor([((t*13 + (h%2)*7 + d*3)%31-15)/128
                      for t in range(tokens) for h in range(16) for d in range(128)], dtype=torch.float32).reshape(tokens,16,128)
    k = torch.tensor([((t*5 + (h%2)*11 + d*7)%29-14)/128
                      for t in range(tokens) for h in range(16) for d in range(128)], dtype=torch.float32).reshape(tokens,16,128)
    v = torch.tensor([((t*7 + (h%4)*13 + d*5)%61-30)/32
                      for t in range(tokens) for h in range(32) for d in range(128)], dtype=torch.float32).reshape(tokens,32,128)
    g = torch.tensor([-(1+(t*3+h%4)%11)/256 for t in range(tokens) for h in range(32)], dtype=torch.float32).reshape(tokens,32)
    beta = torch.tensor([(8+(t+(h%4)*3)%9)/32 for t in range(tokens) for h in range(32)], dtype=torch.float32).reshape(tokens,32)
    initial = torch.tensor([((value*3+key*5+(h%4)*7)%37-18)/4096
                            for h in range(32) for value in range(128) for key in range(128)], dtype=torch.float32).reshape(32,128,128)
    inputs = {name: dict(bytes=len(raw(t)), sha256=hashlib.sha256(raw(t)).hexdigest())
              for name,t in [('q',q),('k',k),('v_f32',v),('g',g),('beta',beta),('initial',initial)]}
    with torch.inference_mode():
        for label, dtype in [('bf16',torch.bfloat16),('fp16',torch.float16)]:
            result, state = source.torch_chunk_gated_delta_rule(
                q.cuda().unsqueeze(0), k.cuda().unsqueeze(0), v.cuda().to(dtype).unsqueeze(0),
                g.cuda().unsqueeze(0), beta.cuda().unsqueeze(0),
                initial_state=initial.cuda().transpose(-1,-2).contiguous().unsqueeze(0),
                output_final_state=True, use_qk_l2norm_in_kernel=False)
            result = result.to(dtype).reshape(tokens,32,128).cpu()
            state = state[0].transpose(-1,-2).contiguous().cpu()
            # Prove that retaining four heads loses no reference information.
            for head in range(32):
                assert raw(result[:,head]) == raw(result[:,head%4])
                assert raw(state[head]) == raw(state[head%4])
            folder = out/label
            folder.mkdir()
            fields = {}
            for name, tensor in [('output.bin',result[:,:4]),('state.f32',state[:4])]:
                data = raw(tensor)
                (folder/name).write_bytes(data)
                fields[name] = dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
            records.append(dict(profile=label,fields=fields))
    metadata = dict(source_sha256=SOURCE_SHA256, transformers=transformers.__version__, torch=str(torch.__version__),
                    torch_cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    source_function='torch_chunk_gated_delta_rule', tokens=tokens, retained_head_patterns=4,
                    source_tf32=False, state_layout='value,key', inputs=inputs, records=records,
                    checkpoint_weights_used=False, model_quality_accepted=False, performance_result=False)
    (out/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)


if __name__ == '__main__':
    main()
