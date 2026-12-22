#define NO_MAIN
#include "selector.cpp"
#include "old.h"
#include "v1.h"
#include <fstream>
#include <cassert>
#include <iostream>
#include <array>
#include <vector>
#include <string>
using IDs=std::vector<int32_t>;
__attribute__((noinline)) IDs original(const uint8_t* p,int w,int h,int) {return historical_exact(p,w,h);}
__attribute__((noinline)) IDs current(const uint8_t* p,int w,int h,int t) {return mtmd_pixel_prune(p,w,h,t);}
int main(){
    std::mt19937 rng(4224);
    for (int i=0; i<14; i++) {
        int w=2048,h=2048;
        std::vector<uint8_t> data;
        if(i<10){
            std::ifstream in("gui"+std::to_string(i)+".rgb",std::ios::binary);
            in.read((char*)&w,4);in.read((char*)&h,4);
            assert(in && w>0 && h>0 && w<=4096 && h<=4096);
            data.resize(w*h*3);in.read((char*)data.data(),data.size());assert(in);
        } else data=sample(i==13?4:i-10,w);
        std::vector<int> order={-1,0,4};
        std::vector<std::array<double,7>> results;
        for(int j=-10;j<80;++j){
            std::shuffle(order.begin(),order.end(),rng);
            for(int t:order){
                auto a=data.data();
                auto fn=t<0?original:current;
                double c=ms(CLOCK_THREAD_CPUTIME_ID),s=ms(CLOCK_MONOTONIC);
                size_t count=0;
                for(int k=0;k<5;k++) count+=fn(a,w,h,t).size();
                double e=ms(CLOCK_MONOTONIC),d=ms(CLOCK_THREAD_CPUTIME_ID);
                int n=w*h/1024;
                if(j>=0) results.push_back({double(i),double(t),double(n),count==0?double(n):count/5.,(e-s)/5,(d-c)/5,double(j)});
            }
        }
        for(auto &r:results)printf("%.0f %.0f %.0f %.0f %.7f %.7f %.0f\n",r[0],r[1],r[2],r[3],r[4],r[5],r[6]);
        fflush(stdout);
    }
}
