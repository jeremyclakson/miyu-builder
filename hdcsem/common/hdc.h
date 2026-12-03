#pragma once
#include <stdint.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
static inline int hdc_popcnt64(uint64_t x){ return (int)__popcnt64(x); }
#else
static inline int hdc_popcnt64(uint64_t x){ return __builtin_popcountll(x); }
#endif

/* 10,000-bit binary hypervector: 157 uint64 words (last word: 48 valid bits). */
#define HD_DIM 10000
#define HD_WORDS ((HD_DIM + 63) / 64)     /* 157 */
#define HD_LAST_BITS (HD_DIM % 64)        /* 48 */

typedef struct { uint64_t w[HD_WORDS]; } HV;   /* 1256 bytes */

static inline void hv_zero(HV *v) { memset(v->w, 0, sizeof(v->w)); }

/* deterministic token -> hypervector: FNV-1a seed + xorshift64* fill */
static inline void hv_from_token(HV *v, const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (const unsigned char *p=(const unsigned char*)s; *p; ++p){h^=*p;h*=1099511628211ull;}
    uint64_t x = h | 1ull;
    for (int i=0;i<HD_WORDS;++i){x^=x<<13;x^=x>>7;x^=x<<17;v->w[i]=x;}
    if (HD_LAST_BITS) v->w[HD_WORDS-1] &= (1ull<<HD_LAST_BITS)-1;
}

/* rotate-left by r bits over exactly HD_DIM bits */
static inline void hv_rotl(const HV *a, int r, HV *out) {
    r %= HD_DIM; if (r<0) r+=HD_DIM;
    hv_zero(out);
    for (int bit=0; bit<HD_DIM; ++bit) {
        int src = bit - r; if (src<0) src += HD_DIM;
        if ((a->w[src>>6] >> (src&63)) & 1) out->w[bit>>6] |= (1ull<<(bit&63));
    }
}

/* Bind = rotate A left by r, then XOR B. Unbind = bind with -r. */
static inline void hv_bind(const HV *a,int r,const HV *b,HV *out){
    hv_rotl(a,r,out);
    for(int i=0;i<HD_WORDS;++i) out->w[i]^=b->w[i];
    if(HD_LAST_BITS) out->w[HD_WORDS-1]&=(1ull<<HD_LAST_BITS)-1;
}
static inline void hv_unbind(const HV *a,int r,const HV *b,HV *out){ hv_bind(a,-r,b,out); }

/* Bundle: majority of three vectors */
static inline void hv_bundle3(const HV *a,const HV *b,const HV *c,HV *out){
    for(int i=0;i<HD_WORDS;++i){uint64_t x=a->w[i],y=b->w[i],z=c->w[i];
        out->w[i]=(x&y)|(x&z)|(y&z);}
}

/* Hamming distance (hardware POPCNT) and similarity */
static inline int hv_dist(const HV *a,const HV *b){
    int d=0;
    for(int i=0;i<HD_WORDS;++i) d+=hdc_popcnt64(a->w[i]^b->w[i]);
    if(HD_LAST_BITS){uint64_t m=~((1ull<<HD_LAST_BITS)-1);
        d-=hdc_popcnt64((a->w[HD_WORDS-1]^b->w[HD_WORDS-1])&m);}
    return d;
}
static inline int hv_sim(const HV *a,const HV *b){return HD_DIM-hv_dist(a,b);}

static inline uint64_t hv_fp(const HV *v){
    uint64_t h=1469598103934665603ull;
    for(int i=0;i<HD_WORDS;++i){h^=v->w[i];h*=1099511628211ull;}
    return h;
}
