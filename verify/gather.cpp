#define NO_MAIN
#include "selector.cpp"
#include "ggml-cpu.h"
#include <cassert>
int main(){
 ggml_cpu_init();
 for(int m=0;m<6;m++)for(int t:{0,4,8}){
  auto a=sample(m==5?4:m,2048);
  if(m==5)a[(31*2048+63)*3+2]=0;
  auto k=mtmd_pixel_prune(a.data(),2048,2048,t);
  const int n=k.empty()?4096:k.size();
  auto ctx=ggml_init({150ul<<20,nullptr,false});
  auto graph=ggml_new_graph(ctx);
  auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,4096,4096);
  auto idx=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,n);
  memset(x->data,0,ggml_nbytes(x));
  for(int i=0;i<4096;i++) ((float*)x->data)[4096*i]=float(i);
  auto y=ggml_get_rows(ctx,x,idx);
  ggml_build_forward_expand(graph,y);
  auto plan=ggml_graph_plan(graph,1,nullptr);
  std::vector<uint8_t> tmp(plan.work_size);plan.work_data=tmp.data();
  std::vector<double> cpu,wall,gcpu,sel,sw,gw;
  for(int i=-10;i<60;i++){
   double start=ms(CLOCK_MONOTONIC),c=ms(CLOCK_THREAD_CPUTIME_ID);
   auto ids=mtmd_pixel_prune(a.data(),2048,2048,t);
   double b=ms(CLOCK_THREAD_CPUTIME_ID),bt=ms(CLOCK_MONOTONIC);
   assert(ids.size()==k.size());
   if(!ids.empty()){
    memcpy(idx->data,ids.data(),ids.size()*4);
    assert(ggml_graph_compute(graph,&plan)==GGML_STATUS_SUCCESS);
   }
   double e=ms(CLOCK_THREAD_CPUTIME_ID),et=ms(CLOCK_MONOTONIC);
   if(i>=0){cpu.push_back(e-c);wall.push_back(et-start);sel.push_back(b-c);sw.push_back(bt-start);gcpu.push_back(e-b);gw.push_back(et-bt);}
  }
  for(size_t j=0;j<k.size();j++)assert(((float*)y->data)[4096*j]==k[j]);
  printf("mode %d threshold %d keep %d\n",m,t,n);stats("selector CPU",sel);stats("wall",sw);puts("");if(!k.empty()){stats("gather CPU",gcpu);stats("wall",gw);puts("");}stats("combined CPU",cpu);stats("wall",wall);puts("");fflush(stdout);
  ggml_free(ctx);
 }
}
