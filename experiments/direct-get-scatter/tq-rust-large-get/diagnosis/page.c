#include <stdint.h>
#include <stddef.h>
#include <string.h>
static inline void copy_rep(uint8_t *d, const uint8_t *s, size_t n) {
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
}
typedef void* (*Cpy)(void*,const void*,size_t);
static volatile Cpy copy_fn=memcpy;
void copy_512(uint8_t *dst, const uint8_t *src, const uint32_t *rows, size_t chunk,int align,int mode) {
    for (size_t i=0;i<512;i++) {
        size_t n=256*1024;
        uint8_t *d=dst+rows[i]*n;
        const uint8_t *s=src+i*n;
        size_t head=align?(-(uintptr_t)d & 4095):0;
        if (head) { if(mode)copy_rep(d,s,head);else copy_fn(d,s,head); }
        for(size_t j=head;j<n;j+=chunk) {
            size_t k=n-j<chunk?n-j:chunk;
            if(mode)copy_rep(d+j,s+j,k);else copy_fn(d+j,s+j,k);
        }
    }
}
