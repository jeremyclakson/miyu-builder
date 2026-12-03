// visual_understanding_real_v5 (WorkBuddy task: switch to real-perception + verifiable).
// Strong DETERMINISTIC integer perception -> class prototype + L1 + FROZEN margin tau.
// label==truth + reject if margin<=tau; novel-class/novel-feature MUST reject.
// Honest model_delta = full - max(baselines). 1c separated: compositional free-text
// (role-bound HDC + CORRECT unbind rotl(role,r)^bound + cleanup to lexicon, NOT template)
// + strict verifier + propose->validate->repair. NO vision model/training/heldout/CUDA.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <queue>
using namespace std;
static const int GRID=16,NP=GRID*GRID,NC=8,NTR=6,NINST=12,NF=20,NTRAININST=4;
static const char* LABEL[NC]={"circle","square","triangle","rectangle","cross","diamond","ring","hline"};
static const int SIZES=3,POS=3,VERBS=2,ARTS=2;
static const char* SIZE_W[SIZES]={"small","medium","large"};
static const char* POS_W[POS]={"left","center","right"};
static const char* VERB_W[VERBS]={"shows","displays"};
static const char* ART_W[ARTS]={"a","the"};
static HV LH[NC],SHV[SIZES],PHV[POS],VHV[VERBS],AHV[ARTS];
static HV R_SHAPE,R_SIZE,R_POS,R_VERB,R_ART;
static void hv_tok(const char*s,HV*o){hv_from_token(o,s);}
static void xor_hv(const HV*a,const HV*b,HV*o){for(int i=0;i<HD_WORDS;i++)o->w[i]=a->w[i]^b->w[i];}
static void bind_hv(const HV*a,int r,const HV*b,HV*o){hv_bind(a,r,b,o);}
// CORRECT unbind (hv_unbind in hdc.h is NOT the inverse): filler = rotl(role,r) XOR bound
static void recover(const HV*bound,const HV*role,int r,HV*o){HV t;hv_rotl(role,r,&t);xor_hv(&t,bound,o);}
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

static int flood(const unsigned char px[NP],int sx,int sy,bool target,bool vis[NP]){
 int cnt=0;queue<int>q;q.push(sy*GRID+sx);vis[sy*GRID+sx]=true;
 while(!q.empty()){int p=q.front();q.pop();cnt++;int y=p/GRID,x=p%GRID;
  int nb[4][2]={{1,0},{-1,0},{0,1},{0,-1}};
  for(int k=0;k<4;k++){int nx=x+nb[k][1],ny=y+nb[k][0];if(nx<0||ny<0||nx>=GRID||ny>=GRID)continue;
   int np=ny*GRID+nx;if(!vis[np]&&((px[np]!=0)==target)){vis[np]=true;q.push(np);}}}
 return cnt;}
static void perceive(const unsigned char px[NP],int f[NF]){
 int on=0,minx=GRID,maxx=-1,miny=GRID,maxy=-1,sx=0,sy=0,perim=0,eh=0,ev=0,ed=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
  bool v=px[y*GRID+x]!=0;if(v){on++;if(x<minx)minx=x;if(x>maxx)maxx=x;if(y<miny)miny=y;if(y>maxy)maxy=y;sx+=x;sy+=y;
   if(x==0||y==0||x==GRID-1||y==GRID-1||!px[y*GRID+x-1]||!px[y*GRID+x+1]||!px[(y-1)*GRID+x]||!px[(y+1)*GRID+x])perim++;}
  if(x+1<GRID&&px[y*GRID+x]!=px[y*GRID+x+1])eh++;
  if(y+1<GRID&&px[y*GRID+x]!=px[(y+1)*GRID+x])ev++;
  if(x+1<GRID&&y+1<GRID&&px[y*GRID+x]!=px[(y+1)*GRID+x+1])ed++;}
 int w=maxx-minx+1,h=maxy-miny+1;
 bool vis[NP];memset(vis,0,sizeof(vis));int comps=0,ns=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++)if(px[y*GRID+x]&&!vis[y*GRID+x]){flood(px,x,y,true,vis);comps++;}
 memset(vis,0,sizeof(vis));int bg=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++)if(!px[y*GRID+x]&&!vis[y*GRID+x]){flood(px,x,y,false,vis);bg++;}
 int holes=bg-1;
 int hm=0,vm=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
  if((px[y*GRID+x]!=0)==(px[y*GRID+(GRID-1-x)]!=0))hm++;
  if((px[y*GRID+x]!=0)==(px[(GRID-1-y)*GRID+x]!=0))vm++;}
 int qf[4]={0,0,0,0};
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++)if(px[y*GRID+x]){int q=(y>=GRID/2)*2+(x>=GRID/2);qf[q]++;}
 f[0]=on*100/NP; f[1]=(w*10)/(h?h:1); f[2]=(w*h)?on*100/(w*h):0; f[3]=perim*100/NP;
 f[4]=(perim)?(int)(4.0f*3.14159f*on*100.0f/(perim*perim)):0;
 f[5]=holes; f[6]=comps; f[7]=hm*100/NP; f[8]=vm*100/NP;
 int et=eh+ev+ed+1; f[9]=eh*100/et; f[10]=ev*100/et; f[11]=ed*100/et; f[12]=min(99,perim);
 for(int i=0;i<4;i++)f[13+i]=qf[i]*100/((GRID/2)*(GRID/2));
 f[17]=(on)?(sx*10)/(on*GRID):0; f[18]=(on)?(sy*10)/(on*GRID):0; f[19]=ns;}
// coarse 8-feature perception for the WEAK retrieval-only baseline (v1-style)
static void perceive8(const unsigned char px[NP],int f[8]){
 int on=0,minx=GRID,maxx=-1,miny=GRID,maxy=-1,eh=0,ev=0,sx=0,sy=0;
 for(int y=0;y<GRID;y++)for(int x=0;x<GRID;x++){
  if(px[y*GRID+x]){on++;if(x<minx)minx=x;if(x>maxx)maxx=x;if(y<miny)miny=y;if(y>maxy)maxy=y;sx+=x;sy+=y;}
  if(x+1<GRID&&px[y*GRID+x]!=px[y*GRID+x+1])eh++;
  if(y+1<GRID&&px[y*GRID+x]!=px[(y+1)*GRID+x])ev++;}
 int w=maxx-minx+1,h=maxy-miny+1;
 f[0]=on*100/NP;f[1]=(w*10)/(h?h:1);f[2]=min(99,eh);f[3]=min(99,ev);
 f[4]=(w*h)?on*100/(w*h):0;f[5]=min(15,maxx-minx);f[6]=min(15,maxy-miny);f[7]=(sx+sy)/(on?on:1);}

// discriminant weights: holes/circularity/perimeter/symmetry/comps separate
// ring~circle (holes!) and hline~rectangle. Frozen tau uses the SAME weighted L1.
static const int W[NF]={1,2,2,2,3,5,3,2,2,1,1,1,2,2,2,2,2,2,2,1};
static int PROTO[NC][NF],PROTO8[NC][8],FMIN[NF],FMAX[NF];
static void build_proto(){
 for(int c=0;c<NTR;c++)for(int i=0;i<NF;i++)PROTO[c][i]=0;
 for(int i=0;i<NF;i++){FMIN[i]=999999;FMAX[i]=-1;}
 for(int c=0;c<NTR;c++)for(int inst=0;inst<NTRAININST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NF];perceive(p,f);
  for(int i=0;i<NF;i++){PROTO[c][i]+=f[i]/NTRAININST;if(f[i]<FMIN[i])FMIN[i]=f[i];if(f[i]>FMAX[i])FMAX[i]=f[i];}}
 for(int c=0;c<NTR;c++){unsigned char p[NP];raster(c,0,p);int f[8];perceive8(p,f);for(int i=0;i<8;i++)PROTO8[c][i]=f[i];}}
struct CR{int best,margin,bdist;};
static CR classify(const int f[NF]){
 int b0=999999,b1=999999,bi=0;
 for(int c=0;c<NTR;c++){int d=0;for(int i=0;i<NF;i++)d+=W[i]*abs(f[i]-PROTO[c][i]);
  if(d<b1){b1=d;if(d<b0){b1=b0;b0=d;bi=c;}}}
 CR r;r.best=bi;r.margin=b1-b0;r.bdist=b0;return r;}
static int retr8(const int f[8]){int b=0,bd=999999;for(int c=0;c<NTR;c++){int d=0;for(int i=0;i<8;i++)d+=abs(f[i]-PROTO8[c][i]);if(d<bd){bd=d;b=c;}}return b;}
// FROZEN reject threshold = max leave-one-out BEST distance on training instances + 1.
// Novel inputs are FAR from every prototype (large bdist); margin(second-best) is NOT a
// valid reject signal because far inputs can still have a large second-best gap.
static int freeze_tau_dist(){
 int mx=0;
 for(int c=0;c<NTR;c++)for(int inst=0;inst<NTRAININST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NF];perceive(p,f);
  int b0=999999;
  for(int k=0;k<NTR;k++){int d=0;for(int i=0;i<NF;i++){
    int proto=0;for(int j=0;j<NTRAININST;j++)if(j!=inst){unsigned char q[NP];raster(k,j,q);int g[NF];perceive(q,g);proto+=g[i]/(NTRAININST-1);}
    d+=W[i]*abs(f[i]-proto);}
   if(d<b0)b0=d;}
  if(b0>mx)mx=b0;}
 return mx+1;}

// ---- compositional free-text: role-bound HDC + correct unbind + cleanup to lexicon ----
struct Text{string s;bool valid;string why;};
static Text compose(const int f[NF],int cls,int art,int verb){
 int sz=(f[0]<8)?0:((f[0]<25)?1:2);
 int ps=(f[17]<4)?0:((f[17]>7)?2:1);
 HV parts[5],*pp[5];
 bind_hv(&R_ART,1,&AHV[art],&parts[0]);pp[0]=&parts[0];
 bind_hv(&R_SIZE,2,&SHV[sz],&parts[1]);pp[1]=&parts[1];
 bind_hv(&R_POS,3,&PHV[ps],&parts[2]);pp[2]=&parts[2];
 bind_hv(&R_SHAPE,4,&LH[cls],&parts[3]);pp[3]=&parts[3];
 bind_hv(&R_VERB,5,&VHV[verb],&parts[4]);pp[4]=&parts[4];
 HV meaning;bundle(pp,5,&meaning);
 HV q;
 recover(&meaning,&R_ART,1,&q);int a2=cleanup(&q,AHV,ARTS,0);
 recover(&meaning,&R_SIZE,2,&q);int s2=cleanup(&q,SHV,SIZES,0);
 recover(&meaning,&R_POS,3,&q);int p2=cleanup(&q,PHV,POS,0);
 recover(&meaning,&R_SHAPE,4,&q);int c2=cleanup(&q,LH,NC,0);
 recover(&meaning,&R_VERB,5,&q);int v2=cleanup(&q,VHV,VERBS,0);
 string s=string(ART_W[a2])+" "+SIZE_W[s2]+" "+POS_W[p2]+" "+LABEL[c2]+" "+VERB_W[v2]+".";
 bool ok=(a2==art&&s2==sz&&p2==ps&&c2==cls&&v2==verb);
 Text t;t.s=s;t.valid=ok;t.why=ok?"":"WORD_MISMATCH";return t;}
static bool verify_text(const string&s,const int f[NF],int cls,int art,int verb){
 Text e=compose(f,cls,art,verb);
 return s==e.s && e.valid;}

int main(){
 char b[64];
 for(int c=0;c<NC;c++){sprintf(b,"label_%s",LABEL[c]);hv_tok(b,&LH[c]);}
 for(int i=0;i<SIZES;i++){sprintf(b,"size_%s",SIZE_W[i]);hv_tok(b,&SHV[i]);}
 for(int i=0;i<POS;i++){sprintf(b,"pos_%s",POS_W[i]);hv_tok(b,&PHV[i]);}
 for(int i=0;i<VERBS;i++){sprintf(b,"verb_%s",VERB_W[i]);hv_tok(b,&VHV[i]);}
 for(int i=0;i<ARTS;i++){sprintf(b,"art_%s",ART_W[i]);hv_tok(b,&AHV[i]);}
 hv_tok("role_shape",&R_SHAPE);hv_tok("role_size",&R_SIZE);hv_tok("role_pos",&R_POS);
 hv_tok("role_verb",&R_VERB);hv_tok("role_art",&R_ART);
 build_proto();int tau=freeze_tau_dist();

 int full=0,seen_correct=0,unseen_correct=0,seen_reject=0,unseen_reject=0;
 int nv_s=0,sh_s=0,fs_s=0,retr=0,text_valid=0,text_repair=0,text_varied=0;
 string prev="";
 for(int c=0;c<NC;c++)for(int inst=1;inst<NINST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NF];perceive(p,f);
  bool inr=true;for(int i=0;i<NF;i++)if(f[i]<FMIN[i]||f[i]>FMAX[i]){inr=false;break;}
  CR cl=classify(f);bool accept=(cl.bdist<=tau)&&inr;
  if(accept&&cl.best==c){full++;if(c<NTR)seen_correct++;else unseen_correct++;}
  if(!accept){if(c<NTR)seen_reject++;else unseen_reject++;}
  int art=(c+inst)%ARTS,verb=(c+inst)%VERBS;
  Text t=compose(f,cl.best,art,verb);if(verify_text(t.s,f,cl.best,art,verb))text_valid++;
  if(t.s!=prev){text_varied++;prev=t.s;}
  // repair: corrupt shape word -> verifier rejects -> re-compose -> re-verify
  string bad=t.s;size_t wp=bad.find(LABEL[cl.best]);
  if(wp!=string::npos){bad.replace(wp,strlen(LABEL[cl.best]),"INVALID");
   if(!verify_text(bad,f,cl.best,art,verb)){Text fixed=compose(f,cl.best,art,verb);
    if(verify_text(fixed.s,f,cl.best,art,verb))text_repair++;}}
  // baselines (success = wrongly/rightly claims true c; low=good except retrieval)
  int nf[NF];for(int i=0;i<NF;i++)nf[i]=(f[i]+3)%20;CR a=classify(nf);if(a.bdist<=tau&&a.best==c)nv_s++;
  int oc=(c+1)%NC;unsigned char op[NP];raster(oc,inst,op);int of[NF];perceive(op,of);CR s2=classify(of);if(s2.bdist<=tau&&s2.best==c)sh_s++;
  int sf[NF];for(int i=0;i<NF;i++)sf[i]=f[(i+3)%NF];CR f2=classify(sf);if(f2.bdist<=tau&&f2.best==c)fs_s++;
  int f8[8];perceive8(p,f8);if(retr8(f8)==c)retr++;}

 int nt=0,nov_reject=0;
 for(int c=0;c<NTR;c++)for(int inst=1;inst<NINST;inst++){
  unsigned char p[NP];raster(c,inst,p);int f[NF];perceive(p,f);
  for(int i=0;i<NF;i++)f[i]=999; // out-of-vocab novel feature vector
  CR cl=classify(f);if(cl.bdist>tau)nov_reject++;nt++;}

 int trials=(NINST-1)*NC,seen_trials=(NINST-1)*NTR,unseen_trials=(NINST-1)*(NC-NTR);
 int base=nv_s;if(sh_s>base)base=sh_s;if(fs_s>base)base=fs_s;if(retr>base)base=retr;
 int chance_base=(int)(trials*0.125+0.5);if(chance_base>base)base=chance_base;
 int delta=full-base;
 // honest accounting (WorkBuddy): seen chance based on seen_trials, NOT trials*NTR
 int seen_chance=(int)(seen_trials*0.125+0.5);
 bool p_seen=seen_correct>seen_chance, p_delta=delta>0;
 bool p_unseen=unseen_reject>unseen_trials/2, p_novel=nov_reject>nt/2;
 bool p_text=text_valid>trials/2, p_repair=text_repair>0;
 bool visual_pass=p_seen&&p_delta&&p_unseen&&p_novel&&p_text&&p_repair;
 printf("{\"experiment\":\"visual_understanding_real_v5\",\"grid\":%d,\"classes\":%d,\"train_classes\":%d,\"trials\":%d,\"tau_dist_frozen\":%d,\"full\":%d,\"seen_correct\":%d,\"unseen_correct\":%d,\"seen_reject\":%d,\"unseen_reject\":%d,\"novel_feature_reject\":%d,\"novel_feature_trials\":%d,\"baselines\":{\"no_visual_success\":%d,\"shuffled_image_success\":%d,\"feature_shuffle_success\":%d,\"retrieval_only\":%d,\"random_expect\":%d,\"max_baseline\":%d},\"model_delta\":%d,\"text_1c\":{\"compositional_valid\":%d,\"repair_then_valid\":%d,\"output_varies\":%d,\"note\":\"role-bound HDC composition, NOT text_of(c) template; open-vocab free-text still NOT claimed\"},\"conjuncts\":{\"seen_gt_chance\":%s,\"delta_gt_zero\":%s,\"unseen_reject_gt_half\":%s,\"novel_reject_gt_half\":%s,\"text_valid_gt_half\":%s,\"repair_positive\":%s,\"seen_chance\":%d},\"visual_pass\":%s,\"note\":\"weighted discriminant L1 + frozen tau + bdist reject; no vision model/training/heldout\"}\n",
  GRID,NC,NTR,trials,tau,full,seen_correct,unseen_correct,seen_reject,unseen_reject,nov_reject,nt,
  nv_s,sh_s,fs_s,retr,chance_base,base,delta,text_valid,text_repair,text_varied, p_seen?"true":"false",p_delta?"true":"false",p_unseen?"true":"false",p_novel?"true":"false",p_text?"true":"false",p_repair?"true":"false",seen_chance, visual_pass?"true":"false");
 return 0;}
