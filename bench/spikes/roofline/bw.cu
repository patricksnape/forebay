// Host DRAM memcpy and PCIe H2D/D2H (pinned vs pageable) bandwidth.
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <chrono>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("%s\n",cudaGetErrorString(e));exit(1);}}while(0)
static double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(){
  const size_t N = 512ull<<20; // 512 MiB
  char *a=(char*)aligned_alloc(4096,N), *b=(char*)aligned_alloc(4096,N);
  memset(a,1,N); memset(b,2,N);
  for(int th: {1,2,4,6,12}){
    double best=0;
    for(int r=0;r<3;r++){
      std::vector<std::thread> ts; size_t chunk=N/th; double t=now();
      for(int i=0;i<th;i++) ts.emplace_back([=]{memcpy(b+i*chunk,a+i*chunk,chunk);});
      for(auto&x:ts) x.join(); double bw=N/(now()-t)/1e9; if(bw>best) best=bw;
    }
    printf("host memcpy %2d threads: %6.2f GB/s (copy; DRAM traffic ~2x)\n",th,best);
  }
  char *d; CK(cudaMalloc(&d,N)); char *p; CK(cudaMallocHost(&p,N)); memset(p,3,N);
  cudaEvent_t s,e; cudaEventCreate(&s); cudaEventCreate(&e); float ms;
  auto run=[&](const char* name, void* dst, void* src, cudaMemcpyKind k){
    float best=1e9; for(int r=0;r<5;r++){cudaEventRecord(s); CK(cudaMemcpy(dst,src,N,k)); cudaEventRecord(e); cudaEventSynchronize(e); cudaEventElapsedTime(&ms,s,e); if(ms<best)best=ms;}
    printf("%-22s %6.2f GB/s\n",name,N/(best/1e3)/1e9);};
  run("H2D pinned",d,p,cudaMemcpyHostToDevice);
  run("D2H pinned",p,d,cudaMemcpyDeviceToHost);
  run("H2D pageable",d,a,cudaMemcpyHostToDevice);
  run("D2H pageable",a,d,cudaMemcpyDeviceToHost);
  float best=1e9; for(int r=0;r<5;r++){cudaEventRecord(s); CK(cudaMemcpy(d+N/2,d,N/2,cudaMemcpyDeviceToDevice)); cudaEventRecord(e); cudaEventSynchronize(e); cudaEventElapsedTime(&ms,s,e); if(ms<best)best=ms;}
  printf("%-22s %6.2f GB/s (read+write = 2x)\n","D2D (HBM/GDDR)",(N/2)/(best/1e3)/1e9*2);
}
