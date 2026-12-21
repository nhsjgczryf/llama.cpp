#define NO_MAIN
#include "selector.cpp"
int main(){
 for(int mb:{32,64}){
    std::vector<unsigned char> a(mb<<20,71),b(a.size());
    std::vector<double> direct,rows,wall;
    for(int i=-10;i<60;i++){
        double t=ms(CLOCK_MONOTONIC),c=ms(CLOCK_THREAD_CPUTIME_ID);
        memcpy(b.data(),a.data(),a.size());
        asm volatile("":::"memory");
        double d=ms(CLOCK_THREAD_CPUTIME_ID);
        for(size_t j=0;j<a.size();j+=16384)memcpy(b.data()+j,a.data()+j,16384);
        asm volatile("":::"memory");
        double e=ms(CLOCK_THREAD_CPUTIME_ID);
        if(i>=0){direct.push_back(d-c);rows.push_back(e-d);wall.push_back(ms(CLOCK_MONOTONIC)-t);}
    }
    printf("MiB %d ",mb);stats("direct",direct);stats("rows",rows);stats("both wall",wall);puts("");
 }
}
