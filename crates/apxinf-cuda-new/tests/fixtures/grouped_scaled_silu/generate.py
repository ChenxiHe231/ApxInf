"""Regenerate generic scaled-SiLU reference bytes on the original Torch GPU."""
import argparse
import hashlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()

import torch
import torch.nn.functional as F

assert torch.__version__ == '2.11.0a0+a6c236b9fd.nv26.03.45895693'
assert torch.version.cuda == '13.2'
args.output.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
with torch.inference_mode():
    for name, dtype in [('fp16', torch.float16), ('bf16', torch.bfloat16)]:
        values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(dtype)
        values = values[torch.isfinite(values)].contiguous().cuda()
        result = F.silu(values / 4)
        assert torch.isfinite(result).all()
        raw = result.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        (args.output / (name + '.bin')).write_bytes(raw)
        print(name, values.numel(), hashlib.sha256(raw).hexdigest())
