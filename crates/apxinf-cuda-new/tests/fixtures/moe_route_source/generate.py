from pathlib import Path
import torch,json,hashlib,struct
import os
out=Path(os.environ.get('ROUTER_FIXTURE_OUTPUT','/out/fixtures'));out.mkdir(parents=True,exist_ok=True);meta={}
r=torch.arange(1024,dtype=torch.int64)[:,None];j=torch.arange(256,dtype=torch.int64)[None,:];values=((r*1009+j*9176)%65521).float()/32768-8
for slot in range(8):values[torch.arange(1024),(torch.arange(1024)*13+slot*29)%256]=slot*(.0625+((torch.arange(1024)*29)%23).float()/32)+((torch.arange(1024)*37)%127).float()/64+((torch.arange(1024)*(slot*17+11))%17).float()/1024
for name,dtype,code in [('fp16',torch.float16,1),('bf16',torch.bfloat16,2),('fp32',torch.float32,3)]:
 x=values.to(device='cuda',dtype=dtype);probs=torch.softmax(x,dim=-1,dtype=torch.float32);v,ids=probs.topk(8,dim=-1);w=v/v.sum(dim=-1,keepdim=True)
 # The new API specifies ascending IDs for equal logits. Match selected sets
 # and per-expert weights to original topk; keep tie policy explicit.
 stable_ids=torch.argsort(x.float(),dim=-1,descending=True,stable=True)[:,:8]
 selected_sets_equal=bool(torch.equal(torch.sort(ids,dim=-1).values,torch.sort(stable_ids,dim=-1).values))
 stable_values=probs.gather(-1,stable_ids);assert torch.equal(stable_values,v)
 stable_w=stable_values/v.sum(dim=-1,keepdim=True)
 input_raw=x.cpu().contiguous().view(torch.uint8).numpy().tobytes()
 expected_ids=torch.stack([((torch.arange(1024)*13+slot*29)%256)for slot in range(7,-1,-1)],dim=-1).to(device='cuda')
 assert torch.equal(stable_ids,expected_ids) and selected_sets_equal and torch.equal(stable_w,w)
 raw=stable_w.cpu().contiguous().numpy().tobytes()
 (out/(name+'.bin')).write_bytes(raw);meta[name]=dict(sha256=hashlib.sha256(raw).hexdigest(),input_sha256=hashlib.sha256(input_raw).hexdigest(),rows=1024,original_gpu_topk_ids_and_weights_raw_exact=True)
(out/'metadata.json').write_text(json.dumps(dict(torch_version=torch.__version__,cases=meta,scope='1024 synthetic well-separated cases per profile; independent Torch GPU softmax/topk/normalization; no model data'),indent=2)+'\n')
print('Original Torch GPU1024 synthetic router goldens captured in each profile.',flush=True)
