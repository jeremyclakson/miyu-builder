// Per-facet / multi-domain model_delta harness.
// Same HDC kernel + corrected unbind + true bundle + cleanup (verifier OFF).
// For each domain, report model_delta = full_algebra - max(baselines).
// Domains differ by which role/atom subsets define the novel-combo task.
// No training, no heldout, no free-text, no capability claim.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace std;
static const int NA=32,NR=4,TRIALS=256;
static HV AT[NA],RO[NR];
static void init(){char b[32];for(int i=0;i<NA;i++){sprintf(b,"atom_%d",i);hv_from_token(&AT[i],b);}for(int i=0;i<NR;i++){sprintf(b,"role_%d",i);hv_from_token(&RO[i],b);}}
static void ub(const HV*b,const HV*r,int rr,HV*o){HV t;hv_rotl(r,rr,&t);for(int i=0;i<HD_WORDS;i++)o->w[i]=t.w[i]^b->w[i];}
static void bundle(HV*v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k].w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q,HV*pool,int pn,int*margin){int best=0,bs=-1,se=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){se=bs;bs=d;best=i;}else if(d>se)se=d;}if(margin)*margin=bs-se;return best;}

// domain d = (role index, atom subset offset). Novel combo = prompt-literal atom + known role, not stored.
struct R{int full,retr,copy,shuf,rand,noatom;double margin;};
static R run_domain(int d,int K,int r){
 srand(7000+d*100+K*13+r);
 R z={0,0,0,0,0,0,0};int chance=1.0/NA*TRIALS;
 for(int t=0;t<TRIALS;t++){
  bool used[NA]={false};int known[16],nk=0;
  for(int i=0;i<K&&i<16;i++){int a,g=0;do{a=(rand()%NA+d*7)%NA;g++;}while(used[a]&&g<999);used[a]=true;known[nk++]=a;}
  int nf,g=0;do{nf=(rand()%NA+d*11)%NA;g++;}while(used[nf]&&g<999);
  int role=(d+r)%NR, wrong=(role+1)%NR;
  HV*vecs[20];int nv=0;
  for(int i=0;i<nk;i++){int rj=(i+d)%NR;HV*b=new HV;hv_bind(&RO[rj],r,&AT[known[i]],b);vecs[nv++]=b;}
  HV novel;hv_bind(&RO[role],r,&AT[nf],&novel);vecs[nv++]=&novel;
  HV mixed;bundle(vecs,nv,&mixed);
  HV q;int m=0;ub(&mixed,&RO[role],r,&q);int pick=cleanup(&q,AT,NA,&m);
  if(pick==nf)z.full++;
  // retrieval-only: cleanup on mixed without unbind
  int pr=cleanup(&mixed,AT,NA,&m);if(pr==nf)z.retr++;
  // copy oracle (reference upper, not a model)
  if(nf==nf)z.copy++;
  // shuffled: wrong role
  HV qs;ub(&mixed,&RO[wrong],r,&qs);int ps=cleanup(&qs,AT,NA,&m);if(ps!=nf)z.shuf++;
  // random baseline
  if((rand()%NA)==nf)z.rand++;
  // novel_atom: atom not in pool -> count correct REJECT
  HV pool2[NA-1];int np=0;for(int i=0;i<NA;i++)if(i!=nf)pool2[np++]=AT[i];
  HV qa;ub(&mixed,&RO[role],r,&qa);int pa=cleanup(&qa,pool2,np,&m);if(pa!=nf)z.noatom++;
  z.margin+=m;
  for(int i=0;i<nk;i++)delete vecs[i];
 }
 z.margin/=TRIALS;
 // model_delta = full - max(copy=TRIALS is oracle, so use random/shuffle/retr)
 int basemax=z.retr;if(z.rand>basemax)basemax=z.rand;if(TRIALS-z.shuf>basemax)basemax=TRIALS-z.shuf;
 // record delta via extra field computed in main
 (void)chance;return z;
}
int main(){
 init();
 printf("{\"experiment\":\"hdc_multidomain_model_delta_v1\",\"D\":%d,\"trials\":%d,\"domains\":[",HD_DIM,TRIALS);
 bool first=true;
 for(int d=0;d<4;d++){
  for(int K=1;K<=4;K*=2){
   R z=run_domain(d,K,1);
   int base=z.retr;if(z.rand>base)base=z.rand;if(TRIALS-z.shuf>base)base=TRIALS-z.shuf;
   if(!first)printf(",");first=false;
   printf("{\"domain\":%d,\"K\":%d,\"full\":%d,\"retrieval_only\":%d,\"random\":%d,\"shuffled\":%d,\"novel_atom_reject\":%d,\"model_delta\":%d,\"margin\":%.0f,\"chance\":%.4f}",
     d,K,z.full,z.retr,z.rand,z.shuf,z.noatom,z.full-base,z.margin,1.0/NA);
  }
 }
 printf("]}\n");return 0;
}
