#include "pixel-prune.h"
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <algorithm>
#include <random>
extern "C" int select_rgb(unsigned char *data,int w,int h,int *out) {
    auto k=mtmd_pixel_prune(data,w,h);
    if(k.empty()) {
        for(int i=0;i<w*h/1024;i++)out[i]=i;
        return w*h/1024;
    }
    std::copy(k.begin(),k.end(),out);return k.size();
}
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <chrono>
#define CLOCK_PROCESS_CPUTIME_ID 1
#define CLOCK_MONOTONIC 2
double ms(int id){
    if(id==CLOCK_MONOTONIC)return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    FILETIME a,b,c,d;
    GetProcessTimes(GetCurrentProcess(),&a,&b,&c,&d);
    return (c.dwLowDateTime+d.dwLowDateTime+4294967296.0*(c.dwHighDateTime+d.dwHighDateTime))*1e-4;
}
#else
double ms(clockid_t id) {
    timespec ts; clock_gettime(id,&ts); return ts.tv_sec*1e3+ts.tv_nsec*1e-6;
}
#endif
void stats(const char *name,std::vector<double> a){
    std::sort(a.begin(),a.end());int n=a.size();
    printf("%s median %.4f p95 %.4f range %.4f-%.4f ",name,(a[n/2]+a[(n-1)/2])/2,a[(95*n+99)/100-1],a.front(),a.back());
}
std::vector<uint8_t> sample(int mode,int w) {
    std::vector<uint8_t> a(w*w*3);
    std::mt19937 rng(991);
    if(mode==0||mode==2||mode==3)for(auto &v:a)v=rng();
    if(mode==2)std::fill(a.begin()+a.size()/2,a.end(),0);
    if(mode==3)for(int y=0;y<32;y++)memcpy(&a[y*w*3+96],&a[y*w*3],96);
    if(mode==4)for(int y=31;y<w;y+=32)for(int x=31;x<w;x+=32)a[(y*w+x)*3+2]=(y/32+x/32)%256;
    return a;
}
#ifndef NO_MAIN
int main(){
    for(int m=0;m<5;m++){
        auto a=sample(m,2048);
        std::vector<double> cpu,wall;size_t kept=0;
        for(int i=-10;i<60;i++){
            double t=ms(CLOCK_MONOTONIC), c=ms(CLOCK_THREAD_CPUTIME_ID);
            auto k=mtmd_pixel_prune(a.data(),2048,2048);
            kept=k.empty()?4096:k.size();
            if(i>=0){cpu.push_back(ms(CLOCK_THREAD_CPUTIME_ID)-c);wall.push_back(ms(CLOCK_MONOTONIC)-t);}
        }
        printf("mode %d keep %zu ",m,kept);stats("cpu",cpu);stats("wall",wall);puts("");fflush(stdout);
    }
}
#endif
