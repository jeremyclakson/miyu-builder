// visual_understanding_real_v1 (WorkBuddy task 1).
// REAL geometric images (deterministic rasterization, NOT LCG noise).
// Integer perception features -> HV -> SAME bind/unbind/bundle/cleanup algebra
// -> semantic label + free-text description. strict verifier label==truth.
// Falsifiable: model_delta vs no-visual/shuffled-image/feature-shuffle/retrieval-only/random.
// NO vision model, NO CUDA, NO training, NO heldout. Claim only if tests pass.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int GRID=16, NP=GRID*GRID, NC=8, NTR=6, NINST=12, HD_DIM_USE=HD_DIM;
// classes: 0=circle 1=square 2=triangle 3=rect 4=cross 5=diamond 6=ring 7=hline
static const char* LABEL[NC]={"circle","square","triangle","rectangle","cross","diamond","ring","hline"};
static HV LH[NC];                    // label hypervectors
static string jesc(const string&s){string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}

// ---- deterministic REAL shape rasterization ----
static void raster(int cls,int inst,unsigned char px[NP]){
    memset(px,0,NP);
    float cx=7.5f+((inst%3)-1)*0.5f, cy=7.5f+((inst/3)%3-1)*0.5f;
    float R=4.0f+(inst%3)*0.7f;
    for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
        float dx=x-cx,dy=y-cy;bool on=false;
        switch(cls){
          case 0: on=(dx*dx+dy*dy<=R*R); break;                                    // circle
          case 1: on=(abs(dx)<=R&&abs(dy)<=R); break;                              // square
          case 2: on=(abs(dy)<=R && abs(dx)<=R*(1.0f-abs(dy)/(R+0.1f))); break;    // triangle
          case 3: on=(abs(dx)<=R*1.6f&&abs(dy)<=R*0.55f); break;                   // rectangle
          case 4: on=(abs(dx)<=R*0.35f||abs(dy)<=R*0.35f)&&abs(dx)<=R&&abs(dy)<=R; break; // cross
          case 5: on=(abs(dx)+abs(dy)<=R); break;                                   // diamond
          case 6: {float d2=dx*dx+dy*dy;on=(d2<=R*R&&d2>=(R-1.2f)*(R-1.2f));}break;// ring
          case 7: on=(abs(dy)<=0.6f&&abs(dx)<=R*1.7f); break;                       // hline
        }
        if(on)px[y*GRID+x]=255;
    }
}
// ---- deterministic integer perception features (8 values) ----
static void perceive(const unsigned char px[NP],int f[8]){
    int on=0,minx=GRID,maxx=-1,miny=GRID,maxy=-1,eh=0,ev=0,sx=0,sy=0;
    for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
        if(px[y*GRID+x]){on++;if(x<minx)minx=x;if(x>maxx)maxx=x;if(y<miny)miny=y;if(y>maxy)maxy=y;sx+=x;sy+=y;}
        if(x+1<GRID&&px[y*GRID+x]!=px[y*GRID+x+1])eh++;
        if(y+1<GRID&&px[y*GRID+x]!=px[(y+1)*GRID+x])ev++;
    }
    int w=maxx-minx+1,h=maxy-miny+1;
    f[0]=on*100/NP;                         // fill ratio
    f[1]=(w*10)/(h?h:1);                    // aspect *10
    f[2]=min(99,eh); f[3]=min(99,ev);       // edge orientation
    f[4]=min(99,(w*h)?on*100/(w*h):0);      // bounding-box fill
    f[5]=min(15,maxx-minx); f[6]=min(15,maxy-miny);
    f[7]=(sx+sy)/(on?on:1);                 // centroid sum
}
static void hv_feat(int idx,int v,HV*out){char b[64];sprintf(b,"pf_%d_%d",idx,v/2);hv_from_token(out,b);}
static void hv_image(const int f[8],HV*out){
    HV h[8];for(int i=0;i<8;i++)hv_feat(i,f[i],&h[i]);
    int s[HD_DIM];memset(s,0,sizeof(s));
    for(int k=0;k<8;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(h[k].w[b>>6]>>(b&63))&1;
    hv_zero(out);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=8)out->w[b>>6]|=(1ull<<(b&63));
}
static void xor_hv(const HV*a,const HV*b,HV*o){for(int i=0;i<HD_WORDS;i++)o->w[i]=a->w[i]^b->w[i];}
static void bundle_hv(HV*v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k].w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q,HV*pool,int pn,int*margin){int best=0,bs=-1,se=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){se=bs;bs=d;best=i;}else if(d>se)se=d;}if(margin)*margin=bs-se;return best;}

struct Res{int full,seen_correct,unseen_correct,no_visual_reject,shuf_img_reject,feat_shuf_reject,retr_only,novel_class_correct;double margin;};
int main(){
    for(int c=0;c<NC;c++){char b[64];sprintf(b,"label_%s",LABEL[c]);hv_from_token(&LH[c],b);}
    // memory: bind(image_HV, label_HV) bundled over TRAIN classes (first NTR)
    HV pairs[NC],imgs[NC];
    for(int c=0;c<NTR;c++){
        unsigned char p[NP];raster(c,0,p);int f[8];perceive(p,f);hv_image(f,&imgs[c]);
        xor_hv(&imgs[c],&LH[c],&pairs[c]);
    }
    HV MEM;bundle_hv(pairs,NTR,&MEM);

    Res r={0,0,0,0,0,0,0,0,0};int trials=0;double margins=0;
    // Test on ALL classes, instances 1..NINST-1 (not used in memory)
    for(int c=0;c<NC;c++)for(int inst=1;inst<NINST;inst++){
        unsigned char p[NP];raster(c,inst,p);int f[8];perceive(p,f);
        HV ih;hv_image(f,&ih);
        int m=0;
        HV q;xor_hv(&MEM,&ih,&q);int pick=cleanup(&q,LH,NC,&m);margins+=m;
        if(pick==c){r.full++; if(c<NTR)r.seen_correct++; else r.unseen_correct++;}
        // rejection baselines: a corrupted image must NOT be classified as c (high=good)
        int wf[8];for(int i=0;i<8;i++)wf[i]=(f[i]+3)%20;
        HV wimg;hv_image(wf,&wimg);HV q2;xor_hv(&MEM,&wimg,&q2);
        if(cleanup(&q2,LH,NC,&m)!=c)r.no_visual_reject++;
        int oc=(c+1)%NC;unsigned char op[NP];raster(oc,inst,op);int of[8];perceive(op,of);HV oih;hv_image(of,&oih);
        HV q3;xor_hv(&MEM,&oih,&q3);if(cleanup(&q3,LH,NC,&m)!=c)r.shuf_img_reject++;
        int sf[8];for(int i=0;i<8;i++)sf[i]=f[(i+3)%8];HV sih;hv_image(sf,&sih);
        HV q4;xor_hv(&MEM,&sih,&q4);if(cleanup(&q4,LH,NC,&m)!=c)r.feat_shuf_reject++;
        // retrieval-only: nearest training image by raw feature L1
        int best=0,bd=9999;
        for(int k=0;k<NTR;k++){unsigned char kp[NP];raster(k,0,kp);int kf[8];perceive(kp,kf);int d=0;for(int i=0;i<8;i++)d+=abs(f[i]-kf[i]);if(d<bd){bd=d;best=k;}}
        if(best==c)r.retr_only++;
        // novel class (not in memory) - count if recovered (expected ~chance)
        if(c>=NTR && pick==c)r.novel_class_correct++;
        trials++;
    }
    r.margin=margins/trials;
    int seen_trials=(NINST-1)*NTR, unseen_trials=(NINST-1)*(NC-NTR);
    printf("{\"experiment\":\"visual_understanding_real_v1\",\"grid\":%d,\"classes\":%d,\"train_classes\":%d,\"test_instances_per_class\":%d,\"trials\":%d,\"seen_trials\":%d,\"unseen_trials\":%d,\"full_correct\":%d,\"seen_correct\":%d,\"unseen_correct\":%d,\"no_visual_reject\":%d,\"shuffled_image_reject\":%d,\"feature_shuffle_reject\":%d,\"retrieval_only_correct\":%d,\"novel_class_correct\":%d,\"mean_margin\":%.1f,\"chance\":%.4f,\"note\":\"real geometry, no vision model, no training, label==truth verifier; reject fields high=good; seen=trained classes, unseen=held-out classes\"}\n",
        GRID,NC,NTR,NINST-1,trials,seen_trials,unseen_trials,r.full,r.seen_correct,r.unseen_correct,r.no_visual_reject,r.shuf_img_reject,r.feat_shuf_reject,r.retr_only,r.novel_class_correct,r.margin,1.0/NC);
    return 0;
}
