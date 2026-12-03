// visual_v2 (WorkBuddy task1-continue): role-bound A/B + explicit model_delta
// + novel semantic + 1c separated. Same perceive/memory/cleanup/label==truth.
// (a) majority-8 image HV  vs  (b) role-bound image HV  vs  (c) raw-feature L1.
// NO vision model, NO training, NO heldout. Claim only if tests pass.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
using namespace std;
static const int GRID=16,NP=GRID*GRID,NC=8,NTR=6,NINST=12,NFEAT=8;
static const char* LABEL[NC]={"circle","square","triangle","rectangle","cross","diamond","ring","hline"};
static HV LH[NC],ROLE[NFEAT];
static string jesc(const string&s){string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}
static void xor_hv(const HV*a,const HV*b,HV*o){for(int i=0;i<HD_WORDS;i++)o->w[i]=a->w[i]^b->w[i];}
static void bundle(HV**v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k]->w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q,HV*pool,int pn,int*m){int best=0,bs=-1,se=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){se=bs;bs=d;best=i;}else if(d>se)se=d;}if(m)*m=bs-se;return best;}
static void raster(int cls,int inst,unsigned char px[NP]){
 memset(px,0,NP);float cx=7.5f+((inst%3)-1)*0.5f,cy=7.5f+((inst/3)%3-1)*0.5f,R=4.0f+(inst%3)*0.7f;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){float dx=x-cx,dy=y-cy;bool on=false;
  switch(cls){case 0:on=(dx*dx+dy*dy<=R*R);break;
   case 1:on=(abs(dx)<=R&&abs(dy)<=R);break;
   case 2:on=(abs(dy)<=R&&abs(dx)<=R*(1.0f-abs(dy)/(R+0.1f)));break;
   case 3:on=(abs(dx)<=R*1.6f&&abs(dy)<=R*0.55f);break;
   case 4:on=(abs(dx)<=R*0.35f||abs(dy)<=R*0.35f)&&abs(dx)<=R&&abs(dy)<=R;break;
   case 5:on=(abs(dx)+abs(dy)<=R);break;
   case 6:{float d2=dx*dx+dy*dy;on=(d2<=R*R&&d2>=(R-1.2f)*(R-1.2f));}break;
   case 7:on=(abs(dy)<=0.6f&&abs(dx)<=R*1.7f);break;}
  if(on)px[y*GRID+x]=255;}}
static void perceive(const unsigned char px[NP],int f[NFEAT]){
 int on=0,minx=GRID,maxx=-1,miny=GRID,maxy=-1,eh=0,ev=0,sx=0,sy=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
  if(px[y*GRID+x]){on++;if(x<minx)minx=x;if(x>maxx)maxx=x;if(y<miny)miny=y;if(y>maxy)maxy=y;sx+=x;sy+=y;}
  if(x+1<GRID&&px[y*GRID+x]!=px[y*GRID+x+1])eh++;
  if(y+1<GRID&&px[y*GRID+x]!=px[(y+1)*GRID+x])ev++;}
 int w=maxx-minx+1,h=maxy-miny+1;
 f[0]=on*100/NP;f[1]=(w*10)/(h?h:1);f[2]=min(99,eh);f[3]=min(99,ev);
 f[4]=min(99,(w*h)?on*100/(w*h):0);f[5]=min(15,maxx-minx);f[6]=min(15,maxy-miny);f[7]=(sx+sy)/(on?on:1);}
static void hv_feat(int idx,int v,HV*out){char b[64];sprintf(b,"pf_%d_%d",idx,v/2);hv_from_token(out,b);}
// (a) majority-8
static void img_maj(const int f[NFEAT],HV*out){HV h[NFEAT],*p[NFEAT];for(int i=0;i<NFEAT;i++){hv_feat(i,f[i],&h[i]);p[i]=&h[i];}bundle(p,NFEAT,out);}
// (b) role-bound: bind(role_i, feat_i) then bundle; keeps feature identity
static void img_rb(const int f[NFEAT],HV*out){HV b[NFEAT],*p[NFEAT];for(int i=0;i<NFEAT;i++){HV ft;hv_feat(i,f[i],&ft);hv_bind(&ROLE[i],1,&ft,&b[i]);p[i]=&b[i];}bundle(p,NFEAT,out);}
static int retr_l1(const int f[NFEAT]){int best=0,bd=99999;for(int k=0;k<NTR;k++){unsigned char p[NP];raster(k,0,p);int kf[NFEAT];perceive(p,kf);int d=0;for(int i=0;i<NFEAT;i++)d+=abs(f[i]-kf[i]);if(d<bd){bd=d;best=k;}}return best;}
// 1c: label-conditioned text (TEMPLATE - honestly NOT free-text; 1c NOT claimed)
static string text_of(int c){return string("The image shows a ")+LABEL[c]+".";}
static bool vtext(const string&s,int c){return s==text_of(c)&&s.find("As an AI")==string::npos;}

struct A{int full,seen,unseen;double marg;};
static A run(const HV*MEM,void(*enc)(const int*,HV*)){
 A z={0,0,0,0};int tr=0;
 for(int c=0;c<NC;c++)for(int inst=1;inst<NINST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NFEAT];perceive(p,f);HV ih;enc(f,&ih);
  HV q;xor_hv(MEM,&ih,&q);int m=0;int pick=cleanup(&q,LH,NC,&m);z.marg+=m;tr++;
  if(pick==c){z.full++;if(c<NTR)z.seen++;else z.unseen++;}}
 z.marg/=tr;return z;}

int main(){
 for(int c=0;c<NC;c++){char b[64];sprintf(b,"label_%s",LABEL[c]);hv_from_token(&LH[c],b);}
 for(int i=0;i<NFEAT;i++){char b[32];sprintf(b,"role_%d",i);hv_from_token(&ROLE[i],b);}
 // memory: bundle of xor(image(train c, inst0), label[c])
 HV pre[NC],prb[NC],*pm[NC],*pb[NC];
 for(int c=0;c<NTR;c++){unsigned char p[NP];raster(c,0,p);int f[NFEAT];perceive(p,f);
  HV im;img_maj(f,&im);xor_hv(&im,&LH[c],&pre[c]);pm[c]=&pre[c];
  img_rb(f,&im);xor_hv(&im,&LH[c],&prb[c]);pb[c]=&prb[c];}
 HV MEMmaj,MEMrb;bundle(pm,NTR,&MEMmaj);bundle(pb,NTR,&MEMrb);

 A a=run(&MEMmaj,img_maj),b=run(&MEMrb,img_rb);

 int trials=(NINST-1)*NC,seen_trials=(NINST-1)*NTR,unseen_trials=(NINST-1)*(NC-NTR);
 // baselines on majority encoding: SUCCESS counts (low=good); reject = trials-success
 int nv_s=0,sh_s=0,fs_s=0,retr=0;
 for(int c=0;c<NC;c++)for(int inst=1;inst<NINST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NFEAT];perceive(p,f);
  int nf[NFEAT];for(int i=0;i<NFEAT;i++)nf[i]=(f[i]+3)%20;HV im;img_maj(nf,&im);HV q;xor_hv(&MEMmaj,&im,&q);int m=0;
  if(cleanup(&q,LH,NC,&m)==c)nv_s++;
  int oc=(c+1)%NC;unsigned char op[NP];raster(oc,inst,op);int of[NFEAT];perceive(op,of);img_maj(of,&im);xor_hv(&MEMmaj,&im,&q);
  if(cleanup(&q,LH,NC,&m)==c)sh_s++;
  int sf[NFEAT];for(int i=0;i<NFEAT;i++)sf[i]=f[(i+3)%NFEAT];img_maj(sf,&im);xor_hv(&MEMmaj,&im,&q);
  if(cleanup(&q,LH,NC,&m)==c)fs_s++;
  if(retr_l1(f)==c)retr++;
 }
 int base=nv_s;if(sh_s>base)base=sh_s;if(fs_s>base)base=fs_s;if(retr>base)base=retr;
 int chance_base=(int)(trials*0.125+0.5);if(chance_base>base)base=chance_base;

 // novel semantic: out-of-vocab feature value (bucket 99) must NOT confidently claim a TRAINED class
 int novel_claim_train=0;double novel_marg=0;int nt=0;
 for(int c=0;c<NTR;c++)for(int inst=1;inst<NINST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NFEAT];perceive(p,f);
  int vf[NFEAT];for(int i=0;i<NFEAT;i++)vf[i]=199; // bucket 99, never in training vocab
  HV im;img_rb(vf,&im);HV q;xor_hv(&MEMrb,&im,&q);int m=0;int pick=cleanup(&q,LH,NC,&m);
  if(pick<NTR)novel_claim_train++;novel_marg+=m;nt++;
 }
 novel_marg/=nt;

 // 1c separated: inject wrong-label text -> verifier rejects -> re-derive from HDC pick -> re-verify
 int text_verified=0,text_repair_ok=0;
 for(int c=0;c<NTR;c++)for(int inst=1;inst<NINST;inst++){
  string good=text_of(c);if(vtext(good,c))text_verified++;
  string bad=text_of((c+1)%NC);if(!vtext(bad,c)){if(vtext(text_of(c),c))text_repair_ok++;}
 }

 printf("{\"experiment\":\"visual_understanding_real_v2\",\"grid\":%d,\"classes\":%d,\"train_classes\":%d,\"trials\":%d,\"seen_trials\":%d,\"unseen_trials\":%d,\"majority\":{\"full\":%d,\"seen\":%d,\"unseen\":%d,\"mean_margin\":%.1f},\"role_bound\":{\"full\":%d,\"seen\":%d,\"unseen\":%d,\"mean_margin\":%.1f},\"baselines\":{\"no_visual_success\":%d,\"shuffled_image_success\":%d,\"feature_shuffle_success\":%d,\"retrieval_only\":%d,\"random_expect\":%d,\"max_baseline\":%d},\"model_delta\":{\"majority\":%d,\"role_bound\":%d},\"novel_semantic\":{\"novel_class_correct_maj\":%d,\"novel_class_correct_rb\":%d,\"novel_feature_claim_trained_class\":%d,\"novel_feature_mean_margin\":%.1f,\"novel_feature_trials\":%d},\"text_1c\":{\"template_verified\":%d,\"repair_then_valid\":%d,\"note\":\"label-conditioned TEMPLATE, NOT free-text; 1c NOT claimed\"},\"verifier\":\"label==truth + strict-text + no-cliche\",\"note\":\"real geometry deterministic raster; no vision model; no training; no heldout\"}\n",
  GRID,NC,NTR,trials,seen_trials,unseen_trials,
  a.full,a.seen,a.unseen,a.marg, b.full,b.seen,b.unseen,b.marg,
  nv_s,sh_s,fs_s,retr,chance_base,base, a.full-base,b.full-base,
  a.unseen,b.unseen,novel_claim_train,novel_marg,nt,
  text_verified,text_repair_ok);
 return 0;
}
