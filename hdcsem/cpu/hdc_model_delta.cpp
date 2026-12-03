// model_delta probe: separate HDC algebra contribution from retrieval/tool.
// Same input, same cleanup, verifier OFF. If full algebra does NOT beat
// retrieval-only, then novel_combo is a TOOL not a MODEL capability.
// No training, no heldout, no free-text. Deterministic.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
using namespace std;
static const int NA=32, NR=4, TRIALS=256;
static HV AT[NA], RO[NR];
static void init(){char b[32];for(int i=0;i<NA;i++){sprintf(b,"atom_%d",i);hv_from_token(&AT[i],b);}for(int i=0;i<NR;i++){sprintf(b,"role_%d",i);hv_from_token(&RO[i],b);}}
static void ub(const HV* bnd,const HV* role,int r,HV* out){HV t;hv_rotl(role,r,&t);for(int i=0;i<HD_WORDS;i++)out->w[i]=t.w[i]^bnd->w[i];}
static void bundle(HV** v,int n,HV* out){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k]->w[b>>6]>>(b&63))&1;hv_zero(out);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)out->w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV* q,int* m){int best=-1,bs=-1,se=-1;for(int i=0;i<NA;i++){int d=hv_sim(q,&AT[i]);if(d>bs){se=bs;bs=d;best=i;}else if(d>se)se=d;}if(m)*m=bs-se;return best;}

struct R{int n,rec,margin;R():n(0),rec(0),margin(0){}};
static R trial(int K,int r,int mode){
    srand(9000+K*31+r);
    R out;
    for(int t=0;t<TRIALS;t++){
        bool used[NA]={false};int known[16],nk=0;
        for(int i=0;i<K&&i<16;i++){int a,g=0;do{a=rand()%NA;g++;}while(used[a]&&g<999);used[a]=true;known[nk++]=a;}
        int nf,g=0;do{nf=rand()%NA;g++;}while(used[nf]&&g<999);
        int ri=rand()%NR;
        HV* vecs[20];int nv=0;
        for(int i=0;i<nk;i++){int rj=i%NR;HV*b=new HV;hv_bind(&RO[rj],r,&AT[known[i]],b);vecs[nv++]=b;}
        HV novel;hv_bind(&RO[ri],r,&AT[nf],&novel);vecs[nv++]=&novel;
        HV mixed;bundle(vecs,nv,&mixed);
        HV q;int m=0;int pick=-1;
        if(mode==0){ub(&mixed,&RO[ri],r,&q);pick=cleanup(&q,&m);}            // full algebra
        else if(mode==1){pick=cleanup(&mixed,&m);}                             // retrieval-only (no unbind/bundle)
        else if(mode==2){pick=nf;}                                              // oracle copy (reference only)
        else if(mode==3){HV probe;ub(&novel,&RO[ri],r,&probe);pick=cleanup(&probe,&m);} // no-noise upper: unbind alone
        if(pick==nf)out.rec++;
        out.margin+=m;out.n++;
        for(int i=0;i<nk;i++)delete vecs[i];
    }
    out.margin/=TRIALS;return out;
}
int main(){
    init();
    printf("{\"experiment\":\"hdc_model_delta_v1\",\"D\":%d,\"atoms\":%d,\"trials\":%d,\"groups\":[",HD_DIM,NA,TRIALS);
    bool first=true;
    for(int K=1;K<=8;K*=2){
        for(int r=1;r<=3;r++){
            R full=trial(K,r,0), retr=trial(K,r,1), copy=trial(K,r,2), upper=trial(K,r,3);
            double fr=1.0*full.rec/TRIALS, rr=1.0*retr.rec/TRIALS;
            if(!first)printf(",");first=false;
            printf("{\"K\":%d,\"r\":%d,\"full_algebra\":%d,\"retrieval_only\":%d,\"copy_oracle\":%d,\"upper_no_noise\":%d,\"model_delta\":%d,\"full_margin\":%.0f,\"chance\":%.4f}",
                K,r,full.rec,retr.rec,copy.rec,upper.rec,full.rec-retr.rec,(double)full.margin,1.0/NA);
        }
    }
    printf("]}\n");return 0;
}
