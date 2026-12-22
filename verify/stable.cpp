#define NO_MAIN
#include "selector.cpp"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "llama.h"
#include "ggml-backend.h"
#include <cassert>
#include <cmath>
#include <string>
#include <numeric>
#include <memory>
#include <array>
struct image {
    std::vector<uint8_t> data;
    mtmd::input_chunks_ptr chunks;
    const mtmd_input_chunk *chunk=nullptr;
    void prepare(mtmd_context *ctx,int mode,int threshold) {
        data=sample(mode,256);
        if(mode==2) std::fill(data.begin()+data.size()/4,data.end(),0);
        if(mode==4){
            for(int y=0;y<256;y++) for(int x=0;x<256;x++)for(int c=0;c<3;c++)
                data[(y*256+x)*3+c]=100+4*(x/32);
        }
        mtmd::bitmap bmp(256,256,data.data());
        const mtmd_bitmap *bits[]={bmp.ptr.get(),bmp.ptr.get()};
        std::string s=std::string(mtmd_default_marker())+" t "+mtmd_default_marker();
        mtmd_input_text text{s.c_str(),s.size(),false,true};
        chunks.reset(mtmd_input_chunks_init());
        assert(!mtmd_tokenize(ctx,chunks.get(),&text,bits,2));
        int found=0;
        for(size_t i=0;i<mtmd_input_chunks_size(chunks.get());++i){
            auto c=mtmd_input_chunks_get(chunks.get(),i);
            if(mtmd_input_chunk_get_type(c)!=MTMD_INPUT_CHUNK_TYPE_IMAGE)continue;
            ++found;
            chunk=c;
            const size_t n=mtmd_input_chunk_get_n_tokens(c);
            assert(mtmd_input_chunk_get_n_pos(c)==8);
            size_t size=0;
            assert(!mtmd_input_chunk_save(c,nullptr,0,&size));
            std::vector<char> buf(size);
            assert(!mtmd_input_chunk_save(c,buf.data(),size,nullptr));
            mtmd::input_chunk_ptr copy(mtmd_input_chunk_load(buf.data(),size));
            assert(copy && mtmd_input_chunk_get_n_tokens(copy.get())==n && mtmd_input_chunk_get_n_pos(copy.get())==8);
            auto keep=mtmd_pixel_prune(data.data(),256,256,threshold);
            for(auto v:{c,(const mtmd_input_chunk *)copy.get()}) for(size_t j=0;j<n;j++){
                const auto p=mtmd_image_tokens_get_decoder_pos(mtmd_input_chunk_get_tokens_image(v),13,j);
                size_t k=n==64?j:keep.at(j);
                assert(p.t==13 && p.x==13+k%8 && p.y==13+k/8);
            }
            if(n<64){
                assert(!mtmd_input_chunk_load(buf.data(),size-1));
                memset(buf.data()+size-4,0xff,4);
                assert(!mtmd_input_chunk_load(buf.data(),size));
            }
        }
        assert(found==2);
    }
};
int main(int argc,char **argv){
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    llama_model *model=llama_model_load_from_file("q.gguf",mp);
    assert(model);
    const size_t dim=llama_model_n_embd_inp(model);
    auto p=mtmd_context_params_default();
    p.use_gpu=false;p.n_threads=argc>1?atoi(argv[1]):4;p.warmup=false;p.image_max_tokens=64;
    mtmd::context_ptr ctx;
    image a[4][5];
    const int threshold[]={0,0,4,8};
    std::vector<float> baseline, embeddings[4][5];
    for(int b=0;b<4;b++){
        ctx.reset();
        p.pixel_prune=b!=0;p.pixel_prune_threshold=threshold[b];
        ctx.reset(mtmd_init_from_file("mm.gguf",model,p));
        assert(ctx);
        for(int m=0;m<5;m++){
            a[b][m].prepare(ctx.get(),m,threshold[b]);
            auto c=a[b][m].chunk;
            const size_t n=mtmd_input_chunk_get_n_tokens(c);
            printf("check %d %d %zu dim %zu\n",b,m,n,dim);fflush(stdout);
            assert(n==(!b?64:m==1?1:m==2?17:m==3?63:m==4?(b==1?8:b==2?4:3):64));
            assert(!mtmd_encode_chunk(ctx.get(),c));
            auto z=mtmd_get_output_embd(ctx.get());
            for(size_t i=0;i<dim*n;i++) assert(std::isfinite(z[i]));
            embeddings[b][m].assign(z,z+dim*n);
            if(m==0){
                if(!b)baseline.assign(z,z+dim*n);
                else assert(!memcmp(z,baseline.data(),dim*n*sizeof(float)));
            }
        }
    }
    puts("multi-image, decoder positions, serialization, dense bitwise equality and finite embeddings passed");
    auto cp=llama_context_default_params();
    cp.n_ctx=256;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=4;cp.n_threads_batch=4;
    auto ll=llama_init_from_model(model,cp);
    assert(ll);
    std::mt19937 rng(123);
    for(int m:{0,2,4}){
        std::vector<double> times[4],cpu[4];
        std::array<int,4> order={0,1,2,3};
        for(int i=-5;i<20;i++){
            std::shuffle(order.begin(),order.end(),rng);
            for(int b:order){
                llama_memory_clear(llama_get_memory(ll),false);
                llama_pos next=0;
                double t=ms(CLOCK_MONOTONIC),u=ms(CLOCK_PROCESS_CPUTIME_ID);
                assert(!mtmd_helper_decode_image_chunk(ctx.get(),ll,a[b][m].chunk,embeddings[b][m].data(),0,0,128,&next,nullptr,nullptr));
                llama_synchronize(ll);
                assert(next==8);
                double elapsed=ms(CLOCK_MONOTONIC)-t,c=ms(CLOCK_PROCESS_CPUTIME_ID)-u;
                if(i>=0){
                    times[b].push_back(elapsed);cpu[b].push_back(c);
                    printf("sample %d %d %d %.4f %.4f\n",m,i,b,elapsed,c);
                }
            }
        }
        for(int b=0;b<4;b++){
            printf("prefill %d %d ",m,b);stats("wall",times[b]);stats("cpu",cpu[b]);puts("");
        }
        fflush(stdout);
    }
    llama_free(ll);ctx.reset();llama_model_free(model);llama_backend_free();
}
