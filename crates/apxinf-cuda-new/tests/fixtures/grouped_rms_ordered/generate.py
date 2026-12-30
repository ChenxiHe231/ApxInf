from pathlib import Path
import ast,hashlib,json,torch
from torch import nn
import argparse
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.manual_seed(20261216)
p=args.source;raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()=='6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce'
node=next(n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef)and n.name=='Qwen4MoeTextRMSNorm');ns={'torch':torch,'nn':nn};exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
result={'scope':'Pure synthetic original source one-token group4 RMS only; no checkpoint mounted','seed':20261216,'source_sha256':hashlib.sha256(raw).hexdigest(),'profiles':{}}
i=torch.arange(4*4*2048,dtype=torch.int64);h=((i+20261216)*1103515245+12345)&0x7fffffff;x=(((h>>12)%8193-4096).float()/1024).reshape(4,4,2048);x*=torch.tensor([.015625,1.,32.,.5]).reshape(1,4,1);x[0]=0;x[1]=.5;x[2,:,::2]=64;x[2,:,1::2]=-64;i=torch.arange(4*2048,dtype=torch.int64);gamma=((((i*214013+2531011)>>8)%2049-1024).float()/4096).reshape(4,2048);gamma[0,0]=-1;gamma[1,1]=-.999
for name,dt in [('fp16',torch.float16),('bf16',torch.bfloat16)]:
 xx=x.to(dt).cuda();gg=gamma.to(dt).cuda();m=ns['Qwen4MoeTextRMSNorm'](8192,2048).to(device='cuda',dtype=dt);m.weight=nn.Parameter(gg.reshape(8192),requires_grad=False)
 with torch.inference_mode(): yy=torch.cat([m(xx[i:i+1].reshape(1,8192)).reshape(1,4,2048)for i in range(4)])
 data=yy.contiguous().cpu().view(torch.uint8).numpy().tobytes();path=out/(name+'.bin');path.write_bytes(data)
 result['profiles'][name]={'file':path.name,'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
result.update(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),rows=4,groups=4,cols=2048)
(out/'generation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

