#include "../src/kernels.h"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#define CHECK(a) do {auto rc=(a); if(rc){puts(cudaGetErrorString(rc));return 2;}}while(0)
int main(){
 const int n=202048, rows=8;
 std::vector<float> h(n*rows);
 std::mt19937 rng(11);
 for(int i=0;i<n*rows;i++) h[i]=i<n?0.f:float(rng()%4096);
 float *x,*v; int* ids; RankedToken *tiles,*out;
 CHECK(cudaMalloc(&x,h.size()*4)); CHECK(cudaMalloc(&v,1024)); CHECK(cudaMalloc(&ids,1024));
 CHECK(cudaMalloc(&tiles,rows*256*256*sizeof(RankedToken)));
 CHECK(cudaMalloc(&out,rows*256*sizeof(RankedToken)));
 CHECK(cudaMemcpy(x,h.data(),h.size()*4,cudaMemcpyHostToDevice));
 for(int k:{1,3,32,64,127,256}){
  rank_rows_launch(x,rows,n,k,tiles,out,0);
  std::vector<RankedToken> y(rows*k);
  CHECK(cudaMemcpy(y.data(),out,y.size()*sizeof(RankedToken),cudaMemcpyDeviceToHost));
  for(int r=0;r<rows;r++){
   std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
   std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int i,int j){
    float a=h[r*n+i],b=h[r*n+j]; return a>b||(a==b&&i<j);});
   for(int i=0;i<k;i++) if(order[i]!=y[r*k+i].id||h[r*n+order[i]]!=y[r*k+i].value){printf("FAIL %d %d %d\n",k,r,i);return 1;}
  }
  printf("PASS k=%d rows=%d\n",k,rows);
 }
 cudaEvent_t a,b;CHECK(cudaEventCreate(&a));CHECK(cudaEventCreate(&b));
 for(int mode:{0,1,1,0}){
  CHECK(cudaEventRecord(a));
  for(int i=0;i<200;i++){
   if(mode)rank_rows_launch(x+n,1,n,64,tiles,out,0);
   else topk_f32_launch(x+n,n,64,ids,v,0);
  }
  CHECK(cudaEventRecord(b));CHECK(cudaEventSynchronize(b));float ms;
  CHECK(cudaEventElapsedTime(&ms,a,b));printf("parallel=%d %.2f us\n",mode,ms*5);
 }
}
