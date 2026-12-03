// goal6 minimal visual HDC interface (honest, no-training, no-heldout).
// Deterministic synthetic 8x8 grayscale image -> integer features -> HV
// -> SAME bind/unbind/bundle/cleanup algebra + strict verifier.
// NO vision model, NO multimodal claim, render_contract_pass != visual_pass.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
using namespace std;
static const int PIX=64, NA=32, NR=3, N=120, TRIALS=256;
static HV AT[NA],RO[NR];
static string jesc(const string&s){string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}
static void init(){char b[32];for(int i=0;i<NA;i++){sprintf(b,"vatom_%d",i);hv_from_token(&AT[i],b);}for(int i=0;i<NR;i++){sprintf(b,"role_%d",i);hv_from_token(&RO[i],b);}}
// deterministic synthetic 8x8 image (seed -> pixel ints 0..255)
static void make_img(int seed,unsigned char px[PIX]){
    unsigned int x=(unsigned int)seed*1103515245u+12345u;
    for(int i=0;i<PIX;i++){x=x*1103515245u+12345u;px[i]=(unsigned char)((x>>16)&255);}
}
// deterministic integer features: 4x4 block means (16) + edge count (1) -> 17 ints
static void feats(const unsigned char px[PIX],int out[17]){
    for(int b=0;b<16;b++){
        int r=(b/4)*2,c=(b%4)*2,s=0;
        for(int dr=0;dr<2;dr++)for(int dc=0;dc<2;dc++)s+=px[(r+dr)*8+(c+dc)];
        out[b]=s/4;
    }
    int e=0;
    for(int y=0;y<8;y++)for(int x=0;x<7;x++)e+=abs((int)px[y*8+x]-(int)px[y*8+x+1]);
    out[16]=e%256;
}
// map a feature value to a deterministic atom index (same algebra, no model)
static int atom_of(int v){return (v%NA+NA)%NA;}
static void ub(const HV*b,const HV*r,int rr,HV*o){HV t;hv_rotl(r,rr,&t);for(int i=0;i<HD_WORDS;i++)o->w[i]=t.w[i]^b->w[i];}
static void bundle(HV**v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k]->w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q,HV*pool,int pn,int*margin){int best=0,bs=-1,se=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){se=bs;bs=d;best=i;}else if(d>se)se=d;}if(margin)*margin=bs-se;return best;}

struct R{int full,retr,shuf,novel_atom;double margin;};
static R probe(int K,int r){
 srand(5555+K*7+r);R z={0,0,0,0,0};
 for(int t=0;t<TRIALS;t++){
  unsigned char img[PIX];make_img(1000+rand()%9000,img);
  int f[17];feats(img,f);
  // known atoms from features, novel filler = one feature atom NOT in knowns
  int known[8],nk=0;bool used[NA]={false};
  for(int i=0;i<K&&i<8;i++){int a,g=0;do{a=atom_of(f[i%17]+rand()%3);g++;}while(used[a]&&g<99);used[a]=true;known[nk++]=a;}
  int nf=atom_of(f[16]+rand()%5),g=0;while(used[nf]&&g<99){nf=(nf+1)%NA;g++;}
  int role=0,wrong=1;
  HV storage[8];HV* parts[8];int np=0;
  for(int i=0;i<nk;i++){hv_bind(&RO[(i+1)%NR],r,&AT[known[i]],&storage[np]);parts[np]=&storage[np];np++;}
  hv_bind(&RO[role],r,&AT[nf],&storage[np]);parts[np]=&storage[np];np++;
  HV mixed;bundle(parts,np,&mixed);
  HV q;ub(&mixed,&RO[role],r,&q);int m=0;int pick=cleanup(&q,AT,NA,&m);z.margin+=m;
  if(pick==nf)z.full++;
  int pr=cleanup(&mixed,AT,NA,&m);if(pr==nf)z.retr++;
  HV qs;ub(&mixed,&RO[wrong],r,&qs);if(cleanup(&qs,AT,NA,&m)!=nf)z.shuf++;
  HV pool2[NA-1];int pn=0;for(int i=0;i<NA;i++)if(i!=nf)pool2[pn++]=AT[i];
  HV qa;ub(&mixed,&RO[role],r,&qa);if(cleanup(&qa,pool2,pn,&m)!=nf)z.novel_atom++;
 }
 z.margin/=TRIALS;return z;
}
int main(){
 init();
 printf("{\"experiment\":\"hdc_visual_hdc_v0\",\"D\":%d,\"trials\":%d,\"input\":\"synthetic 8x8 grayscale\",\"features\":\"4x4 block means + edge\",\"note\":\"NO vision model, render_contract_pass != visual_pass, no multimodal claim\",\"groups\":[",
   HD_DIM,TRIALS);
 bool first=true;
 for(int K=1;K<=4;K*=2){for(int r=1;r<=2;r++){
  R z=probe(K,r);int base=z.retr;if((TRIALS-z.shuf)>base)base=TRIALS-z.shuf;
  if(!first)printf(",");first=false;
  printf("{\"K\":%d,\"r\":%d,\"full\":%d,\"retrieval_only\":%d,\"shuffled_reject\":%d,\"novel_atom_reject\":%d,\"model_delta\":%d,\"margin\":%.0f,\"chance\":%.4f}",
    K,r,z.full,z.retr,z.shuf,z.novel_atom,z.full-base,z.margin,1.0/NA);
 }}
 printf("]}\n");return 0;
}
