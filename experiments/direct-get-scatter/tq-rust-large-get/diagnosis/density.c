#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>
#include <string.h>
#include <sys/mman.h>

static inline void copy_rep(uint8_t *d, const uint8_t *s, size_t n) {
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
}
static inline void copy_vector(uint8_t *d, const uint8_t *s, size_t n) {
    for (size_t j=0;j<n;j+=64) {
        __m256i a=_mm256_loadu_si256((const void*)(s+j+32));
        __m256i b=_mm256_loadu_si256((const void*)(s+j));
        _mm256_storeu_si256((void*)(d+j+32),a);
        _mm256_storeu_si256((void*)(d+j),b);
    }
}
typedef void* (*Cpy)(void*,const void*,size_t);
static volatile Cpy copy_fn=memcpy;
void copy_512(uint8_t *dst, const uint8_t *src, const uint32_t *rows, int mode) {
    for (size_t i=0;i<512;i++) {
        size_t n=256*1024;
        uint8_t *d=dst+rows[i]*n;
        const uint8_t *s=src+i*n;
        switch(mode) {
            case 0: memcpy(d,s,n);break;
            case 1: copy_rep(d,s,n);break;
            case 2: copy_vector(d,s,n);break;
            case 3: for(size_t j=0;j<n;j+=2048) copy_fn(d+j,s+j,2048);break;
            case 4: for(size_t j=0;j<n;j+=4096) copy_rep(d+j,s+j,4096);break;
        }
    }
}
int cold_prefixes(uint8_t *dst,int npages) {
    if(!npages)return 0;
    for(int r=0;r<512;r++)if(madvise(dst+r*(256*1024),npages*4096,MADV_DONTNEED))return -1;
    return 0;
}
