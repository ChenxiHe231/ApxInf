#include "apxinf_cuda/attention.h"
#include "apxinf_cuda/runtime.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

void ck(int s) { if(s) throw std::runtime_error(apxinf_last_error()); }
void cu(cudaError_t s) { if(s) throw std::runtime_error(cudaGetErrorString(s)); }
struct Buffer {
  void* p=nullptr; size_t n;
  explicit Buffer(size_t bytes): n(bytes) { cu(cudaMalloc(&p,n)); }
  ~Buffer() { if(p) cudaFree(p); }
  void fill_half() {
    std::vector<uint16_t> data(n/2,0x3f00);
    cu(cudaMemcpy(p,data.data(),n,cudaMemcpyHostToDevice));
  }
};
void check(const Buffer& output) {
  std::vector<uint16_t> data(output.n/2);
  cu(cudaMemcpy(data.data(),output.p,output.n,cudaMemcpyDeviceToHost));
  for(auto u:data) {
    uint32_t bits=uint32_t(u)<<16;float v;memcpy(&v,&bits,4);
    if(!std::isfinite(v)||std::abs(v-.5f)>.004f) throw std::runtime_error("constant attention output failed");
  }
}
std::vector<std::string> split(const std::string& line) {
  std::istringstream in(line);std::vector<std::string> out;std::string item;
  while(std::getline(in,item,'|'))out.push_back(item);return out;
}
int main(int argc,char** argv) {try {
  if(argc!=5)throw std::runtime_error("retune-attention tune|restore BANK CONTRACTS OUT");
  bool tune=std::string(argv[1])=="tune";
  if(!tune&&std::string(argv[1])!="restore")throw std::runtime_error("bad mode");
  setenv("APXINF_REQUIRE_RECIPES",tune?"0":"1",1);setenv("APXINF_FA2_PACKED_GQA","0",1);
  std::string bank=argv[2];std::ifstream input(argv[3]);std::ofstream out(argv[4]);
  out<<"contract\tkey_tokens\tsummary\n";
  apxinf_runtime_t runtime=nullptr;ck(apxinf_runtime_create_with_autotune(0,tune,&runtime));
  ck(apxinf_runtime_set_default_cache_dir(runtime,bank.c_str()));
  cudaStream_t stream;cu(cudaStreamCreate(&stream));
  std::string line;int id=0,count=0;
  while(std::getline(input,line)) {
    auto v=split(line);size_t i=0;
    auto number=[&](){return std::stoll(v.at(i++));};
    apxinf_attention_spec_t s{};
    s.version=number();s.semantic=number();s.qkv_layout=number();s.dtype=number();s.output_dtype=number();s.mask=number();
    s.batch=number();s.query_tokens=number();
    bool live=v.at(i)=="decode-bucket-4096";
    if(live){i++;number();number();s.key_tokens=1;s.key_capacity=1;}else{s.key_tokens=number();s.key_capacity=number();}
    s.query_heads=number();s.kv_heads=number();s.head_dim=number();s.dynamic_decode=number();
    if(live){if(v.at(i++)!="decode-live")throw std::runtime_error("bad live contract");s.query_start=0;}else{s.query_start=number();}
    s.segments=number();s.max_segment_tokens=number();s.scale_is_default=number();
    s.q_alignment=number();s.k_alignment=number();s.v_alignment=number();s.output_alignment=number();s.offsets_alignment=number();
    auto workspace=number();auto graph=number();auto deterministic=number();
    if(i!=v.size()||s.dtype!=2||s.output_dtype!=2||s.batch!=1||s.semantic!=1||s.qkv_layout||s.dynamic_decode||s.segments)
      throw std::runtime_error("unsupported plan contract");
    int64_t capacity=live?4096:s.key_capacity;
    Buffer q(s.query_tokens*s.query_heads*s.head_dim*2),k(capacity*s.kv_heads*s.head_dim*2),value(k.n),output(q.n);
    q.fill_half();k.fill_half();value.fill_half();
    apxinf_attention_bindings_t b{};b.query=q.p;b.key=k.p;b.value=value.p;b.output=output.p;b.stream=stream;b.scale=1.f/std::sqrt(float(s.head_dim));b.output_scale=1;
    apxinf_attention_policy_t p{uint64_t(workspace),uint32_t(tune),0,uint32_t(graph),uint32_t(deterministic),bank.c_str()};
    int64_t last=(!tune&&live)?4096:s.key_tokens;
    for(int64_t length=s.key_tokens;length<=last;length++) {
      if(live){s.key_tokens=length;s.key_capacity=length;s.query_start=length-1;}
      apxinf_attention_execution_t e=nullptr;ck(apxinf_attention_prepare(runtime,&s,&p,&b,&e));
      std::string summary=apxinf_attention_summary(e);
      if(summary.find(tune?"source=tuned":"source=recipe")==std::string::npos&&summary.find("source=memory")==std::string::npos)
        throw std::runtime_error("expected fresh tune/exact restore: "+summary);
      ck(apxinf_attention_enqueue(e));cu(cudaStreamSynchronize(stream));check(output);
      if(length==s.key_tokens&&(length==1||!live||length==4096)) {
        cu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ck(apxinf_attention_enqueue(e));
        cudaGraph_t g=nullptr;cu(cudaStreamEndCapture(stream,&g));cudaGraphExec_t compiled=nullptr;cu(cudaGraphInstantiate(&compiled,g,0));
        cu(cudaGraphLaunch(compiled,stream));cu(cudaStreamSynchronize(stream));check(output);
        cu(cudaGraphExecDestroy(compiled));cu(cudaGraphDestroy(g));
      }
      out<<id<<'\t'<<length<<'\t'<<summary<<'\n';out.flush();apxinf_attention_destroy(e);count++;
    }
    std::cout<<"CONTRACT "<<id++<<" passed"<<std::endl;
  }
  cu(cudaDeviceSynchronize());apxinf_runtime_destroy(runtime);cu(cudaStreamDestroy(stream));
  if(!id)throw std::runtime_error("empty plan");
  std::cout<<"COMPLETE "<<count<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
