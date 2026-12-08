#include "apxinf_cuda/gemm.h"
#include "apxinf_cuda/runtime.h"
#include "adapters/gemm/internal.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>

void ck(int status) { if (status) throw std::runtime_error(apxinf_last_error()); }
void cu(cudaError_t status) { if (status) throw std::runtime_error(cudaGetErrorString(status)); }
void blas(cublasStatus_t status) { if(status!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("reference cuBLAS error "+std::to_string(status)); }
struct Buffer {
  void* p = nullptr;
  size_t n;
  explicit Buffer(size_t bytes): n(bytes) { cu(cudaMalloc(&p, bytes)); }
  ~Buffer() { if (p) cudaFree(p); }
};
struct Row { int family; std::vector<long long> v; };
apxinf_gemm_spec_t spec(const Row& r) {
  const auto& v = r.v; apxinf_gemm_spec_t s{};
  s.version=v[0];s.semantic=v[1];s.m=v[2];s.n=v[3];s.k=v[4];
  s.a_dtype=v[5];s.b_dtype=v[6];s.accumulation_dtype=v[7];s.output_dtype=v[8];
  s.quantization=v[9];s.b_layout=v[10];s.numerics=v[11];s.b_is_immutable=v[12];
  s.a_alignment=v[13];s.b_alignment=v[14];s.bias_alignment=v[15];s.residual_alignment=v[16];
  s.a_scales_alignment=v[17];s.b_scales_alignment=v[18];s.a_block_scales_alignment=v[19];
  s.b_block_scales_alignment=v[20];s.sf_vec_size=v[21];s.output_alignment=v[22];
  s.alpha_is_unit=v[23];s.output_scale_is_unit=v[24];return s;
}
void fill(Buffer& b, unsigned dtype) {
  if (dtype != 2) { cu(cudaMemset(b.p, dtype == 3 ? 0x30 : 0x22, b.n)); return; }
  std::vector<uint16_t> chunk(std::min<size_t>(b.n / 2, 1 << 20), 0x3f00);
  for (size_t off = 0; off < b.n; off += chunk.size() * 2)
    cu(cudaMemcpy(static_cast<char*>(b.p) + off, chunk.data(), std::min(chunk.size()*2, b.n-off), cudaMemcpyHostToDevice));
}
uint32_t mixed(int row,int col,bool weight) {
  uint32_t h=uint32_t(row)*0x9e3779b9u ^ uint32_t(col)*0x85ebca6bu ^ (weight?0xa53a9f17u:0x297a2d39u);
  h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;return h^(h>>16);
}
float pattern(int row,int col,bool weight) {
  const float values[8]={.5f,1.f,2.f,3.f,-.5f,-1.f,-2.f,-3.f};
  return values[mixed(row,col,weight)&7];
}
float block_scale(int row,int block,bool weight){return mixed(row,block+7919,weight)&1?1.f:.5f;}
std::vector<unsigned char> fill_pattern(Buffer& b,unsigned dtype,int rows,int cols,bool weight,bool nk=false) {
  std::vector<unsigned char> data(b.n);
  for(size_t i=0;i<size_t(rows)*cols;i++) {
    int row=nk?int(i%rows):int(i/cols),col=nk?int(i/rows):int(i%cols);
    float value=pattern(row,col,weight),absolute=std::abs(value);
    if(dtype==2){uint32_t bits;memcpy(&bits,&value,4);uint16_t bf=bits>>16;memcpy(data.data()+i*2,&bf,2);}
    else if(dtype==3)data[i]=(absolute==.5f?0x30:absolute==1?0x38:absolute==2?0x40:0x44)|(value<0?0x80:0);
    else {unsigned nibble=(absolute==.5f?1:absolute==1?2:absolute==2?4:5)|(value<0?8:0);data[i/2]|=nibble<<((i%2)*4);}
  }
  cu(cudaMemcpy(b.p,data.data(),data.size(),cudaMemcpyHostToDevice));return data;
}
void unchanged(const Buffer& b,const std::vector<unsigned char>& before) {
  std::vector<unsigned char> after(b.n);cu(cudaMemcpy(after.data(),b.p,b.n,cudaMemcpyDeviceToHost));
  if(after!=before)throw std::runtime_error("input buffer modified");
}
void fill_reference(Buffer& b,int rows,int cols,bool weight,bool block_scaled) {
  std::vector<uint16_t> values(size_t(rows)*cols);
  for(int row=0;row<rows;row++)for(int col=0;col<cols;col++) {
    float v=pattern(row,col,weight);
    if(block_scaled)v*=weight?block_scale(col,row/16,true):block_scale(row,col/16,false);
    uint32_t bits;memcpy(&bits,&v,4);values[size_t(row)*cols+col]=bits>>16;
  }
  cu(cudaMemcpy(b.p,values.data(),b.n,cudaMemcpyHostToDevice));
}
std::vector<unsigned char> packed_scales(Buffer& destination,int rows,int k,bool weight,cudaStream_t stream) {
  std::vector<unsigned char> values(size_t(rows)*k/16);
  for(int row=0;row<rows;row++)for(int col=0;col<k/16;col++)values[size_t(row)*(k/16)+col]=block_scale(row,col,weight)==1?0x38:0x30;
  Buffer raw(values.size());cu(cudaMemcpy(raw.p,values.data(),values.size(),cudaMemcpyHostToDevice));
  ck(apxinf_gemm_nvfp4_pack_block_scales(raw.p,destination.p,rows,k,16,stream));cu(cudaStreamSynchronize(stream));
  std::vector<unsigned char> result(destination.n);cu(cudaMemcpy(result.data(),destination.p,destination.n,cudaMemcpyDeviceToHost));return result;
}
std::vector<uint16_t> full_precision(const apxinf_gemm_spec_t& s,void* output,void* reference,float alpha,double& max_scaled) {
  std::vector<uint16_t> expected(size_t(s.m)*s.n);cu(cudaMemcpy(expected.data(),reference,expected.size()*2,cudaMemcpyDeviceToHost));
  // Independently check up to 128 distinct oracle points (all for tiny outputs).
  int points=std::min<size_t>(128,expected.size());
  for(int point=0;point<points;point++) {
    size_t ix=(expected.size()-1)*point/std::max(1,points-1);int row=ix/s.n,col=ix%s.n;double sum=0;
    for(int inner=0;inner<s.k;inner++) {
      double a=pattern(row,inner,false),b=pattern(inner,col,true);
      if(s.quantization==4){a*=block_scale(row,inner/16,false);b*=block_scale(col,inner/16,true);}
      sum+=a*b;
    }
    float e=float(sum*alpha);uint32_t bits;memcpy(&bits,&e,4);uint16_t rounded=(bits+0x7fff+((bits>>16)&1))>>16;
    if(expected[ix]!=rounded)throw std::runtime_error("BF16 oracle differs from independent FP64 point");
  }
  std::vector<uint16_t> actual(size_t(s.m)*s.n);cu(cudaMemcpy(actual.data(),output,actual.size()*2,cudaMemcpyDeviceToHost));
  double error=0,signal=0,energy=0,dot=0;max_scaled=0;
  for(size_t i=0;i<actual.size();i++) {
    uint32_t bits=uint32_t(actual[i])<<16;float v;memcpy(&v,&bits,4);
    bits=uint32_t(expected[i])<<16;float ef;memcpy(&ef,&bits,4);double e=ef;
    if(!std::isfinite(v)||!std::isfinite(e))throw std::runtime_error("nonfinite precision output or reference");
    double d=v-e;error+=d*d;signal+=e*e;energy+=double(v)*v;dot+=v*e;max_scaled=std::max(max_scaled,std::abs(d)/std::max(1.,std::abs(e)));
  }
  double relative_l2=std::sqrt(error/std::max(signal,1e-20));
  double cosine=(signal<=1e-20&&energy<=1e-20)?1:dot/std::sqrt(std::max(1e-40,signal*energy));
  if(max_scaled>.08||relative_l2>.05||cosine<.9999)throw std::runtime_error("frozen full-output precision failed: "+std::to_string(max_scaled)+","+std::to_string(relative_l2)+","+std::to_string(cosine));
  std::cout<<"PRECISION "<<s.m<<' '<<s.n<<' '<<s.k<<' '<<max_scaled<<' '<<relative_l2<<' '<<cosine<<" oracle_points="<<points<<std::endl;
  return actual;
}
std::string clean(std::string s) { for (auto& c: s) if (c=='\n'||c=='\t'||c=='\r') c=' '; return s; }
std::vector<uint16_t> samples(const apxinf_gemm_spec_t& s, void* output) {
  std::vector<uint16_t> result(24);
  for(int j=0;j<24;j++) {
    size_t ix=(size_t(s.m)*s.n-1)*j/23;
    cu(cudaMemcpy(&result[j],static_cast<char*>(output)+ix*2,2,cudaMemcpyDeviceToHost));
  }
  return result;
}
double check_output(const apxinf_gemm_spec_t& s, void* output, float alpha) {
  const double expected = (s.a_dtype == 6 ? 1. : .5) * (s.b_dtype == 6 ? 1. : .5) * s.k * alpha;
  double error = 0;
  for (int j=0; j<24; j++) {
    size_t ix = (size_t(s.m)*s.n-1)*j/23;
    uint16_t u; cu(cudaMemcpy(&u, static_cast<char*>(output)+ix*2, 2, cudaMemcpyDeviceToHost));
    uint32_t bits = uint32_t(u)<<16; float value; memcpy(&value,&bits,4);
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite output");
    error = std::max(error, std::abs(value-expected)/(1+std::abs(expected)));
  }
  if (error > .08) throw std::runtime_error("constant-input sampled accuracy failed");
  return error;
}
int main(int argc, char** argv) { try {
  bool stable=argc>1&&std::string(argv[1])=="stable-router";
  if (argc != (stable?6:5)) throw std::runtime_error("retune-gemm tune|restore|precision|stable-router BANK CONTRACTS OUT [BASELINE_BANK]");
  bool tune = std::string(argv[1]) == "tune" || stable;
  bool precision = std::string(argv[1]) == "precision";
  if (!tune && !precision && std::string(argv[1]) != "restore") throw std::runtime_error("bad mode");
  std::string bank=argv[2];
  setenv("APXINF_REQUIRE_RECIPES", tune ? "0" : "1", 1);
  std::ifstream input(argv[3]); std::map<int,std::vector<Row>> groups; std::string line;
  while (std::getline(input,line)) {
    std::istringstream in(line); Row r; if (!(in>>r.family)) continue;
    long long v; while(in>>v) r.v.push_back(v);
    if (r.v.size()!=28) throw std::runtime_error("bad contract row");
    groups[r.family].push_back(r);
  }
  if (groups.empty()) throw std::runtime_error("empty plan");
  apxinf_runtime_t runtime=nullptr; ck(apxinf_runtime_create_with_autotune(0,tune,&runtime));
  ck(apxinf_runtime_set_default_cache_dir(runtime,bank.c_str()));
  apxinf_runtime_t baseline_runtime=nullptr;
  if(stable){ck(apxinf_runtime_create_with_autotune(0,0,&baseline_runtime));ck(apxinf_runtime_set_default_cache_dir(baseline_runtime,argv[5]));}
  cudaStream_t stream; cu(cudaStreamCreate(&stream));
  std::ofstream out(argv[4]); out<<"family\tm\tn\tk\tchoice\terror\tseconds\tsummary\n";
  int count=0; auto start=std::chrono::steady_clock::now();
  for (const auto& group: groups) {
    const auto& rows=group.second; auto s=spec(rows.back());
    long long maxm=0; for(const auto& r: rows) maxm=std::max(maxm,r.v[2]);
    Buffer a(size_t(maxm)*s.k*(s.a_dtype==2?2:1)/(s.a_dtype==6?2:1));
    Buffer b(size_t(s.n)*s.k*(s.b_dtype==2?2:1)/(s.b_dtype==6?2:1));
    Buffer output(size_t(maxm)*s.n*2+512);
    Buffer as(s.quantization==4?apxinf_gemm_nvfp4_scale_buffer_bytes(maxm,s.k,s.sf_vec_size):256);
    Buffer bs(s.quantization==4?apxinf_gemm_nvfp4_scale_buffer_bytes(s.n,s.k,s.sf_vec_size):256);
    std::vector<unsigned char> original_a,original_b;
    if(precision){original_a=fill_pattern(a,s.a_dtype,maxm,s.k,false);original_b=fill_pattern(b,s.b_dtype,s.k,s.n,true,s.quantization==4);}
    else{fill(a,s.a_dtype);fill(b,s.b_dtype);}
    cu(cudaMemset(as.p,0x38,as.n));cu(cudaMemset(bs.p,0x38,bs.n));
    std::unique_ptr<Buffer> reference_a,reference_b,reference_output;
    std::vector<unsigned char> original_bs;
    cublasHandle_t reference_handle=nullptr;
    if(precision){
      reference_a=std::make_unique<Buffer>(size_t(maxm)*s.k*2);reference_b=std::make_unique<Buffer>(size_t(s.k)*s.n*2);reference_output=std::make_unique<Buffer>(size_t(maxm)*s.n*2);
      fill_reference(*reference_a,maxm,s.k,false,s.quantization==4);fill_reference(*reference_b,s.k,s.n,true,s.quantization==4);
      blas(cublasCreate(&reference_handle));blas(cublasSetStream(reference_handle,stream));
      blas(cublasSetMathMode(reference_handle,static_cast<cublasMath_t>(CUBLAS_DEFAULT_MATH|CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
      if(s.quantization==4)original_bs=packed_scales(bs,s.n,s.k,true,stream);
    }
    apxinf_gemm_bindings_t bindings{};bindings.stream=stream;bindings.a=a.p;bindings.b=b.p;
    bindings.b_is_immutable=s.b_is_immutable;bindings.output=static_cast<char*>(output.p)+256;
    bindings.alpha=s.alpha_is_unit?1.f:.5f;bindings.output_scale=1.f;
    if(s.quantization==4){bindings.a_block_scales=as.p;bindings.b_block_scales=bs.p;}
    for(const auto& r: rows) {
      s=spec(r);apxinf_gemm_policy_t policy{uint64_t(r.v[25]),uint32_t(tune),0,uint32_t(r.v[26]),uint32_t(r.v[27]),bank.c_str()};
      std::vector<unsigned char> original_as;
      if(precision){
        if(s.quantization==4)original_as=packed_scales(as,s.m,s.k,false,stream);
        float zero=0;
        blas(cublasGemmEx(reference_handle,CUBLAS_OP_N,CUBLAS_OP_N,s.n,s.m,s.k,&bindings.alpha,reference_b->p,CUDA_R_16BF,s.n,reference_a->p,CUDA_R_16BF,s.k,&zero,reference_output->p,CUDA_R_16BF,s.n,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        cu(cudaStreamSynchronize(stream));
      }
      auto epoch=std::chrono::steady_clock::now();apxinf_gemm_execution_t execution=nullptr;
      ck(apxinf_gemm_prepare(runtime,&s,&policy,&bindings,&execution,nullptr));
      std::string summary=clean(apxinf_gemm_summary(execution));
      if(summary.find(tune?"source=tuned":"source=recipe")==std::string::npos)
        throw std::runtime_error("expected fresh tune/exact restore: "+summary);
      if(stable){
        if(s.n!=256||s.k!=2048||s.a_dtype!=2||s.b_dtype!=2||s.quantization!=0)throw std::runtime_error("stable-router only admits the BF16 256x2048 router");
        apxinf_gemm_policy_t baseline_policy=policy;baseline_policy.online_tune=0;baseline_policy.allow_fallback=1;baseline_policy.cache_dir=argv[5];
        apxinf_gemm_execution_t baseline=nullptr;ck(apxinf_gemm_prepare(baseline_runtime,&s,&baseline_policy,&bindings,&baseline,nullptr));
        std::string baseline_summary=clean(apxinf_gemm_summary(baseline));
        if(baseline_summary.find("source=fallback")!=std::string::npos)throw std::runtime_error("baseline router did not restore");
        apxinf_gemm_choice_t selected{};ck(apxinf_gemm_get_choice(baseline,&selected));
        cudaEvent_t first,last;cu(cudaEventCreate(&first));cu(cudaEventCreate(&last));
        for(int j=0;j<3;j++)ck(apxinf_gemm_enqueue(baseline));
        cu(cudaEventRecord(first,stream));for(int j=0;j<10;j++)ck(apxinf_gemm_enqueue(baseline));cu(cudaEventRecord(last,stream));cu(cudaEventSynchronize(last));
        float ms=0;cu(cudaEventElapsedTime(&ms,first,last));cu(cudaEventDestroy(first));cu(cudaEventDestroy(last));
        if(!std::isfinite(ms)||ms<=0)throw std::runtime_error("invalid stable-router measurement");
        apxinf::gemm::Spec normalized{};static_cast<apxinf_gemm_spec_t&>(normalized)=s;
        const auto key=apxinf::gemm::tuning_keys(normalized,policy,0).key;
        const auto value=std::to_string(selected.provider_id)+" "+std::to_string(selected.implementation_id)+" "+std::to_string(selected.implementation_version)+" "+std::to_string(selected.configuration);
        // This numerical admission rule follows the model-level isolation:
        // remeasure the previously qualified routing choice at this exact
        // Spec after measuring the complete current candidate set. The key
        // comes from this native engine, never a renamed old cache key.
        apxinf::gemm::write_recipe(bank,key,value);
        summary="source=tuned-stable-router measured_ms="+std::to_string(ms/10)+" selected="+value+" baseline=["+baseline_summary+"] timing_winner=["+summary+"]";
        apxinf_gemm_destroy(execution);execution=baseline;
      }
      apxinf_gemm_choice_t c{};ck(apxinf_gemm_get_choice(execution,&c));
      cu(cudaMemset(output.p,0xa5,256));
      auto* tail=static_cast<char*>(bindings.output)+size_t(s.m)*s.n*2;
      cu(cudaMemset(tail,0xa5,256));
      ck(apxinf_gemm_enqueue(execution));cu(cudaStreamSynchronize(stream));
      double error=0;std::vector<uint16_t> full_eager;
      if(precision)full_eager=full_precision(s,bindings.output,reference_output->p,bindings.alpha,error);
      else error=check_output(s,bindings.output,bindings.alpha);
      auto eager_samples=samples(s,bindings.output);
      unsigned char guard[256];
      for(void* p:{output.p,static_cast<void*>(tail)}) {
        cu(cudaMemcpy(guard,p,256,cudaMemcpyDeviceToHost));
        for(auto x:guard) if(x!=0xa5) throw std::runtime_error("output redzone overwritten");
      }
      cu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ck(apxinf_gemm_enqueue(execution));
      cudaGraph_t graph=nullptr;cu(cudaStreamEndCapture(stream,&graph));
      cudaGraphExec_t compiled=nullptr;cu(cudaGraphInstantiate(&compiled,graph,0));
      cu(cudaGraphLaunch(compiled,stream));cu(cudaStreamSynchronize(stream));
      double grapherror=0;
      if(precision){if(full_precision(s,bindings.output,reference_output->p,bindings.alpha,grapherror)!=full_eager)throw std::runtime_error("full Graph output differs");}
      else grapherror=check_output(s,bindings.output,bindings.alpha);
      if(grapherror!=error || samples(s,bindings.output)!=eager_samples) throw std::runtime_error("graph samples differ");
      cu(cudaGraphExecDestroy(compiled));cu(cudaGraphDestroy(graph));
      for(void* p:{output.p,static_cast<void*>(tail)}) {
        cu(cudaMemcpy(guard,p,256,cudaMemcpyDeviceToHost));
        for(auto x:guard)if(x!=0xa5)throw std::runtime_error("graph output redzone overwritten");
      }
      double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-epoch).count();
      out<<r.family<<'\t'<<s.m<<'\t'<<s.n<<'\t'<<s.k<<'\t'<<c.provider_id<<','<<c.implementation_id<<','<<c.implementation_version<<','<<c.configuration<<'\t'<<error<<'\t'<<seconds<<'\t'<<summary<<'\n';out.flush();
      apxinf_gemm_destroy(execution);count++;
      if(precision&&s.quantization==4)unchanged(as,original_as);
      std::cout<<"PROGRESS "<<count<<' '<<r.family<<' '<<s.m<<' '<<seconds<<std::endl;
    }
    if(precision){unchanged(a,original_a);unchanged(b,original_b);if(s.quantization==4)unchanged(bs,original_bs);blas(cublasDestroy(reference_handle));}
  }
  cu(cudaDeviceSynchronize());apxinf_runtime_destroy(runtime);if(baseline_runtime)apxinf_runtime_destroy(baseline_runtime);cu(cudaStreamDestroy(stream));
  std::cout<<"COMPLETE "<<count<<' '<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;return 0;
} catch(const std::exception& e) { std::cerr<<"ERROR "<<e.what()<<std::endl;return 1; } }
