#include "apxinf_cuda/gemm.h"
#include "apxinf_cuda/runtime.h"
#include "adapters/gemm/internal.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

void ck(int s) { if(s) throw std::runtime_error(apxinf_last_error()); }
void cu(cudaError_t s) { if(s) throw std::runtime_error(cudaGetErrorString(s)); }
struct Buffer {
 void* p=nullptr; size_t n=0;
 Buffer(size_t z):n(z) { cu(cudaMalloc(&p,z)); }
 ~Buffer(){ if(p)cudaFree(p); }
};
void readonly_sample(const Buffer& b,int expected){
 unsigned char data[16];
 for(size_t off:{size_t(0),b.n/2,b.n-std::min<size_t>(16,b.n)}){
  size_t count=std::min<size_t>(16,b.n-off);cu(cudaMemcpy(data,static_cast<const char*>(b.p)+off,count,cudaMemcpyDeviceToHost));
  for(size_t j=0;j<count;j++)if(data[j]!=expected)throw std::runtime_error("input storage modified");
 }
}
struct Row { int id,max; std::vector<long long> v; };
apxinf_gemm_spec_t spec(const Row& r,int m) {
 const auto& v=r.v; apxinf_gemm_spec_t s{};
 s.version=v[0];s.semantic=v[1];s.m=m;s.n=v[3];s.k=v[4];
 s.a_dtype=v[5];s.b_dtype=v[6];s.accumulation_dtype=v[7];s.output_dtype=v[8];
 s.quantization=v[9];s.b_layout=v[10];s.numerics=v[11];s.b_is_immutable=v[12];
 s.a_alignment=v[13];s.b_alignment=v[14];s.bias_alignment=v[15];s.residual_alignment=v[16];
 s.a_scales_alignment=v[17];s.b_scales_alignment=v[18];s.a_block_scales_alignment=v[19];
 s.b_block_scales_alignment=v[20];s.sf_vec_size=v[21];s.output_alignment=v[22];
 s.alpha_is_unit=v[23];s.output_scale_is_unit=v[24];return s;
}
std::string clean(std::string s){for(auto& c:s)if(c=='\n'||c=='\t'||c=='\r')c=' ';return s;}
std::string choice(apxinf_gemm_choice_t c){return std::to_string(c.provider_id)+","+std::to_string(c.implementation_id)+","+std::to_string(c.implementation_version)+","+std::to_string(c.configuration);}
double val(uint32_t d){if(d==3)return .5;if(d==6)return 1.;uint32_t u=0x3f3f0000;float f;memcpy(&f,&u,4);return f;}
double sample_error(apxinf_gemm_execution_t e,const apxinf_gemm_spec_t& s,const apxinf_gemm_bindings_t& b){
 ck(apxinf_gemm_enqueue(e));cu(cudaDeviceSynchronize());
 double expected=val(s.a_dtype)*val(s.b_dtype)*s.k*b.alpha,maxerr=0;
 for(int j=0;j<24;j++){
  size_t ix=(static_cast<size_t>(s.m)*s.n-1)*j/23;
  uint16_t u;cu(cudaMemcpy(&u,static_cast<char*>(b.output)+2*ix,2,cudaMemcpyDeviceToHost));
  uint32_t bits=uint32_t(u)<<16;float x;memcpy(&x,&bits,4);
  if(!std::isfinite(x))throw std::runtime_error("nonfinite output");
  maxerr=std::max(maxerr,std::abs(x-expected)/(1+std::abs(expected)));
 }
 if(maxerr>.08)throw std::runtime_error("constant-input sampled accuracy failed: "+std::to_string(maxerr));
 return maxerr;
}
double sample_ready(apxinf_gemm_execution_t e,const apxinf_gemm_spec_t& s,const apxinf_gemm_bindings_t& b){

 double expected=val(s.a_dtype)*val(s.b_dtype)*s.k*b.alpha,maxerr=0;
 for(int j=0;j<3;j++){
  size_t ix=(static_cast<size_t>(s.m)*s.n-1)*j/2;
  uint16_t u;cu(cudaMemcpy(&u,static_cast<char*>(b.output)+2*ix,2,cudaMemcpyDeviceToHost));
  uint32_t bits=uint32_t(u)<<16;float x;memcpy(&x,&bits,4);
  if(!std::isfinite(x))throw std::runtime_error("nonfinite output");
  maxerr=std::max(maxerr,std::abs(x-expected)/(1+std::abs(expected)));
 }
 if(maxerr>.08)throw std::runtime_error("constant-input sampled accuracy failed: "+std::to_string(maxerr));
 return maxerr;
}
float timed(apxinf_gemm_execution_t e,cudaEvent_t a,cudaEvent_t z,cudaStream_t stream){
 // Every candidate receives the same warm-cache preparation immediately
 // before its timed invocation. Alternating order alone is insufficient:
 // a preceding unpacking cuBLAS baseline can evict FP8 inputs from L2.
 ck(apxinf_gemm_enqueue(e));ck(apxinf_gemm_enqueue(e));
 cu(cudaEventRecord(a,stream));ck(apxinf_gemm_enqueue(e));cu(cudaEventRecord(z,stream));cu(cudaEventSynchronize(z));float ms;cu(cudaEventElapsedTime(&ms,a,z));return ms;
}
int main(int argc,char** argv){try{
 if(argc<5)throw std::runtime_error("audit MODE BANK ROWS OUT [LIMIT] [FAMILY] [CHOICES] [ROUNDS]");
 std::string mode=argv[1],bank=argv[2];int limit=argc>5?atoi(argv[5]):65536,only=argc>6?atoi(argv[6]):-1;
 int rounds=argc>8?atoi(argv[8]):5;
 std::map<int,std::vector<apxinf_gemm_choice_t>> alternatives;
 if(argc>7){std::ifstream f(argv[7]);int id;apxinf_gemm_choice_t c{};while(f>>id>>c.provider_id>>c.implementation_id>>c.implementation_version>>c.configuration)alternatives[id].push_back(c);}
 std::ifstream input(argv[3]);std::vector<Row> rows;std::string line;
 while(std::getline(input,line)){std::istringstream is(line);Row r;if(!(is>>r.id>>r.max))continue;long long x;while(is>>x)r.v.push_back(x);if(r.v.size()!=28)throw std::runtime_error("bad template");if(only<0||only==r.id)rows.push_back(r);}
 std::ofstream out(argv[4]);out<<"family\tm\tstatus\tchoice\tprepare_us\tsummary\n";
 auto epoch=std::chrono::steady_clock::now();uint64_t count=0;
 for(auto& r:rows){
  int maximum=(mode=="sweep"||mode=="execute-sweep")?std::min(r.max,limit):r.max;auto s=spec(r,maximum);
  size_t ab=size_t(maximum)*s.k*(s.a_dtype==2?2:1)/(s.a_dtype==6?2:1);
  size_t bb=size_t(s.n)*s.k*(s.b_dtype==2?2:1)/(s.b_dtype==6?2:1);
  Buffer a(ab),b(bb),o(size_t(maximum)*s.n*2+512),as(s.quantization==4?apxinf_gemm_nvfp4_scale_buffer_bytes(maximum,s.k,s.sf_vec_size):256),bs(s.quantization==4?apxinf_gemm_nvfp4_scale_buffer_bytes(s.n,s.k,s.sf_vec_size):256);
  cu(cudaMemset(a.p,s.a_dtype==2?0x3f:s.a_dtype==3?0x30:0x22,ab));cu(cudaMemset(b.p,s.b_dtype==2?0x3f:s.b_dtype==3?0x30:0x22,bb));cu(cudaMemset(as.p,0x38,as.n));cu(cudaMemset(bs.p,0x38,bs.n));cu(cudaDeviceSynchronize());
  apxinf_runtime_t runtime=nullptr;ck(apxinf_runtime_create_with_autotune(0,0,&runtime));ck(apxinf_runtime_set_default_cache_dir(runtime,bank.c_str()));
  apxinf_gemm_policy_t p{uint64_t(r.v[25]),0,1,uint32_t(r.v[26]),uint32_t(r.v[27]),bank.c_str()};
  cudaStream_t stream=nullptr;cu(cudaStreamCreate(&stream));cudaEvent_t exec_first,exec_last;cu(cudaEventCreate(&exec_first));cu(cudaEventCreate(&exec_last));cu(cudaMemset(o.p,0xa5,o.n));
  apxinf_gemm_bindings_t bindings{};bindings.stream=stream;bindings.a=a.p;bindings.b=b.p;bindings.b_is_immutable=s.b_is_immutable;bindings.output=static_cast<char*>(o.p)+256;bindings.alpha=s.alpha_is_unit?1.f:.5f;bindings.output_scale=1;
  if(s.quantization==4){bindings.a_block_scales=as.p;bindings.b_block_scales=bs.p;}
  for(int m=(mode=="sweep"||mode=="execute-sweep")?1:maximum;m<=maximum;m++){
   s.m=m;apxinf_gemm_execution_t e=nullptr;auto t=std::chrono::steady_clock::now();
   int status=apxinf_gemm_prepare(runtime,&s,&p,&bindings,&e,nullptr);
   double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
   apxinf_gemm_choice_t c{};std::string summary=clean(status?apxinf_last_error():apxinf_gemm_summary(e));if(!status)ck(apxinf_gemm_get_choice(e,&c));
   out<<r.id<<'\t'<<m<<'\t'<<status<<'\t'<<choice(c)<<'\t'<<us<<'\t'<<summary<<'\n';
   if(mode=="execute-sweep"&&!status){
    if(c.provider_id!=2||c.implementation_id!=2)throw std::runtime_error("FP8 unpack/non-native provider selected");
    auto* guard=static_cast<char*>(bindings.output)+size_t(m)*s.n*2;
    cu(cudaMemsetAsync(guard,0xa5,256,stream));cu(cudaEventRecord(exec_first,stream));ck(apxinf_gemm_enqueue(e));cu(cudaEventRecord(exec_last,stream));cu(cudaEventSynchronize(exec_last));float elapsed;cu(cudaEventElapsedTime(&elapsed,exec_first,exec_last));
    double error=sample_ready(e,s,bindings);unsigned char check[256];cu(cudaMemcpy(check,guard,256,cudaMemcpyDeviceToHost));for(auto x:check)if(x!=0xa5)throw std::runtime_error("logical output redzone modified");
    out<<"EXEC\t"<<r.id<<'\t'<<m<<'\t'<<elapsed<<'\t'<<error<<'\n';
   }
   if(mode=="bench"&&!status){
    std::vector<apxinf_gemm_execution_t> execs{e};std::vector<std::string> names{"selected:"+choice(c)};std::vector<double> errors{sample_error(e,s,bindings)};
    auto alt=alternatives[r.id];alt.insert(alt.begin(),{1,1,1,0,s.b_layout,p.workspace_limit});std::vector<std::string> seen{choice(c)};
    for(auto ac:alt){if(std::find(seen.begin(),seen.end(),choice(ac))!=seen.end())continue;seen.push_back(choice(ac));ac.weight_layout=s.b_layout;ac.resource_limit=p.workspace_limit;apxinf_gemm_execution_t x=nullptr;
     // The public rebind API rejects uncommitted layout 0. Call the same
     // provider preparation used by normal serving; preserve Spec and storage.
     try {
      const apxinf::gemm::Implementation* impl=nullptr;
      for(const auto& candidate:apxinf::gemm::registry(s.semantic))
       if(candidate.provider_id==ac.provider_id&&candidate.implementation_id==ac.implementation_id&&candidate.implementation_version==ac.implementation_version)impl=&candidate;
      if(!impl)throw std::runtime_error("choice not registered");
      apxinf::gemm::Spec exact{};static_cast<apxinf_gemm_spec_t&>(exact)=s;
      x=reinterpret_cast<apxinf_gemm_execution_t>(apxinf::gemm::prepare(*impl,ac.configuration,exact,p,bindings,0).release());
     }catch(const std::exception& err){std::cerr<<"ALT_REJECT "<<r.id<<' '<<m<<' '<<choice(ac)<<' '<<clean(err.what())<<'\n';cudaGetLastError();continue;}
     try{double error=sample_error(x,s,bindings);execs.push_back(x);names.push_back("choice:"+choice(ac));errors.push_back(error);}catch(const std::exception& err){apxinf_gemm_destroy(x);throw;}
    }
    for(auto x:execs)for(int j=0;j<2;j++)ck(apxinf_gemm_enqueue(x));cu(cudaDeviceSynchronize());
    cudaEvent_t first,last;cu(cudaEventCreate(&first));cu(cudaEventCreate(&last));
    std::vector<std::vector<float>> times(execs.size());
    for(int j=0;j<rounds;j++)for(size_t step=0;step<execs.size();step++){size_t q=j%2?execs.size()-1-step:step;times[q].push_back(timed(execs[q],first,last,stream));}
    for(size_t q=0;q<execs.size();q++){out<<"BENCH\t"<<r.id<<'\t'<<m<<'\t'<<names[q]<<'\t'<<errors[q];for(auto ms:times[q])out<<'\t'<<ms;out<<'\n';}
    if(m<=32){
     std::vector<cudaGraph_t> graphs(execs.size());std::vector<cudaGraphExec_t> compiled(execs.size());std::vector<std::vector<float>> graph_times(execs.size());
     for(size_t q=0;q<execs.size();q++){
      cu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));ck(apxinf_gemm_enqueue(execs[q]));cu(cudaStreamEndCapture(stream,&graphs[q]));cu(cudaGraphInstantiate(&compiled[q],graphs[q],0));
      for(int j=0;j<2;j++)cu(cudaGraphLaunch(compiled[q],stream));
     }
     cu(cudaDeviceSynchronize());
     for(int j=0;j<rounds;j++)for(size_t step=0;step<execs.size();step++){
      size_t q=j%2?execs.size()-1-step:step;cu(cudaGraphLaunch(compiled[q],stream));cu(cudaGraphLaunch(compiled[q],stream));cu(cudaEventRecord(first,stream));cu(cudaGraphLaunch(compiled[q],stream));cu(cudaEventRecord(last,stream));cu(cudaEventSynchronize(last));float ms;cu(cudaEventElapsedTime(&ms,first,last));graph_times[q].push_back(ms);
     }
     for(size_t q=0;q<execs.size();q++){
      out<<"GRAPH\t"<<r.id<<'\t'<<m<<'\t'<<names[q]<<'\t'<<errors[q];for(auto ms:graph_times[q])out<<'\t'<<ms;out<<'\n';cu(cudaGraphExecDestroy(compiled[q]));cu(cudaGraphDestroy(graphs[q]));
     }
    }
    readonly_sample(a,s.a_dtype==2?0x3f:s.a_dtype==3?0x30:0x22);readonly_sample(b,s.b_dtype==2?0x3f:s.b_dtype==3?0x30:0x22);
    if(s.quantization==4){readonly_sample(as,0x38);readonly_sample(bs,0x38);}
    cu(cudaEventDestroy(first));cu(cudaEventDestroy(last));for(size_t q=1;q<execs.size();q++)apxinf_gemm_destroy(execs[q]);
   }
   if(e)apxinf_gemm_destroy(e);count++;
   if(count%1000==0||m==maximum){out.flush();std::cout<<"PROGRESS "<<r.id<<' '<<m<<' '<<count<<' '<<std::chrono::duration<double>(std::chrono::steady_clock::now()-epoch).count()<<std::endl;}
  }
  if(mode=="execute-sweep"){readonly_sample(a,0x30);readonly_sample(b,0x30);unsigned char check[256];cu(cudaMemcpy(check,o.p,256,cudaMemcpyDeviceToHost));for(auto x:check)if(x!=0xa5)throw std::runtime_error("output prefix guard modified");}apxinf_runtime_destroy(runtime);cu(cudaEventDestroy(exec_first));cu(cudaEventDestroy(exec_last));cu(cudaStreamDestroy(stream));
 }
 cu(cudaDeviceSynchronize());std::cout<<"COMPLETE "<<count<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
