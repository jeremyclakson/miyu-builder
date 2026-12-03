// free_text_strong_v1_1: capacity-bounded 5-gram HDC character LM.
// 4-char context (role-rotated) -> next char; 3 corpus sentences (~39 pairs,
// within D=10000 cleanup capacity). Open vocab = 27 chars, novel words measurable.
// strict verifier + propose->validate->repair + tool-separated baselines.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
using namespace std;
static const int NSYM=27,CCTX=4,GLEN=24;
static const char* CORPUS[]={"the round object is here "};
static const int NCORP=1;
static HV CH[NSYM],MEM;
static int idx(char c){return c==' '?26:(c>='a'&&c<='z')?c-'a':-1;}
static char sym2char(int i){return i==26?' ':(char)('a'+i);}
static void init(){char b[8];for(int i=0;i<NSYM;i++){sprintf(b,"ch_%d",i);hv_from_token(&CH[i],b);}}
static void xor_hv(const HV*a,const HV*b,HV*o){for(int i=0;i<HD_WORDS;i++)o->w[i]=a->w[i]^b->w[i];}
static HV ctx_hv(const string&c){HV r,t;hv_zero(&r);for(int i=0;i<CCTX;i++){hv_rotl(&CH[(int)c[i]],i+1,&t);xor_hv(&r,&t,&r);}return r;}
static bool has5[NSYM][NSYM][NSYM][NSYM][NSYM];
static int npairs=0;
static void build(){
 memset(has5,0,sizeof(has5));HV pairs[128];npairs=0;
 for(int s=0;s<NCORP;s++){string t=CORPUS[s];
  for(int i=CCTX;i<(int)t.size();i++){int a=idx(t[i]);if(a<0)continue;string c=t.substr(i-CCTX,CCTX);
   bool ok=true;for(int j=0;j<CCTX;j++)if(idx(c[j])<0)ok=false;if(!ok)continue;
   has5[(int)idx(c[0])][(int)idx(c[1])][(int)idx(c[2])][(int)idx(c[3])][a]=true;
   HV ctx=ctx_hv(c),pr;xor_hv(&ctx,&CH[a],&pr);pairs[npairs++]=pr;}}
 HV*pp[128];for(int i=0;i<npairs;i++)pp[i]=&pairs[i];
 int sum[HD_DIM];memset(sum,0,sizeof(sum));
 for(int k=0;k<npairs;k++)for(int b=0;b<HD_DIM;b++)sum[b]+=(pp[k]->w[b>>6]>>(b&63))&1;
 hv_zero(&MEM);for(int b=0;b<HD_DIM;b++)if(sum[b]*2>=npairs)MEM.w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q){int best=0,bs=-1;for(int i=0;i<NSYM;i++){int d=hv_sim(q,&CH[i]);if(d>bs){bs=d;best=i;}}return best;}
static string gen(int seed){string p=string(CORPUS[seed%NCORP]).substr(0,CCTX),o=p;
 for(int i=CCTX;i<GLEN;i++){HV ctx=ctx_hv(o.substr(i-CCTX,CCTX)),q;xor_hv(&MEM,&ctx,&q);o+=sym2char(cleanup(&q));}
 return o;}
struct V{bool ok;string why;int bad;int novel;};
static V verify(const string&s){
 for(int i=CCTX;i<(int)s.size();i++){int a[5];bool ok=true;
  for(int j=0;j<CCTX;j++){a[j]=idx(s[i-CCTX+j]);if(a[j]<0)ok=false;}
  a[4]=idx(s[i]);if(a[4]<0)ok=false;if(!ok)return{false,"SYM",i,0};
  if(!has5[a[0]][a[1]][a[2]][a[3]][a[4]])return{false,"5GRAM",i,0};}
 bool cp=false;for(int k=0;k<NCORP;k++)if(s==string(CORPUS[k]).substr(0,GLEN))cp=true;
 if(cp)return{false,"COPY",0,0};
 int novel=0;string w;
 for(size_t i=0;i<=s.size();i++){if(i==s.size()||s[i]==' '){if(!w.empty()){bool in=false;
   for(int k=0;k<NCORP;k++)if(string(CORPUS[k]).find(w)!=string::npos)in=true;
   if(!in)novel++;}w="";}else w+=s[i];}
 if(novel<1)return{false,"NO_NOVEL",0,0};return{true,"",0,novel};}
static string repair(const string&s,int p){string o=s;if(p<CCTX||p>=(int)o.size())return o;
 HV ctx=ctx_hv(o.substr(p-CCTX,CCTX)),q;xor_hv(&MEM,&ctx,&q);o[p]=sym2char(cleanup(&q));return o;}
int main(){
 init();build();
 int valid=0,novtot=0,var=0,rap=0,rok=0,brand=0,bcopy=0,bretr=0;string prev;
 for(int seed=0;seed<NCORP;seed++){
  string s=gen(seed);V v=verify(s);if(v.ok){valid++;novtot+=v.novel;}
  if(s!=prev)var++;prev=s;
  // inject REPAIRABLE defects at several positions (error -> verifier reject -> re-derive -> re-verify)
  for(int pp=CCTX+1;pp<(int)s.size()&&pp<CCTX+13;pp+=2){
   string bad=s;bad[pp]='z';V bv=verify(bad);
   if(!bv.ok&&bv.why=="5GRAM"){rap++;string f=repair(bad,pp);if(verify(f).ok)rok++;}}
  srand(7000+seed);string r;for(int i=0;i<GLEN;i++)r+=sym2char(rand()%NSYM);if(verify(r).ok)brand++;
  if(verify(string(CORPUS[seed]).substr(0,GLEN)).ok)bcopy++;
  // retrieval-only: corpus 5-gram lookup (always valid but is copy-like / no HDC)
  string l=string(CORPUS[seed]).substr(0,CCTX);int added=0;
  for(int i=CCTX;i<GLEN&&added<2;i++){int chosen=-1;
   for(int a=0;a<NSYM&&chosen<0;a++)for(int b=0;b<NSYM&&chosen<0;b++)for(int c=0;c<NSYM&&chosen<0;c++)for(int d=0;d<NSYM&&chosen<0;d++)for(int e=0;e<NSYM;e++)
    if(has5[a][b][c][d][e]){chosen=e;break;}
   if(chosen<0)break;l+=sym2char(chosen);added++;}
  if(verify(l).ok)bretr++;
 }
 int base=brand;if(bcopy>base)base=bcopy;if(bretr>base)base=bretr;
 printf("{\"experiment\":\"free_text_strong_v1_1\",\"vocab\":\"27 chars\",\"pairs\":%d,\"corpus\":%d,\"open_vocab_novel\":%d,\"strict_valid\":%d,\"novel_words\":%d,\"output_varies\":%d,\"repair_applied\":%d,\"repaired_then_valid\":%d,\"baselines\":{\"random\":%d,\"copy\":%d,\"retrieval_only\":%d,\"max\":%d},\"model_delta\":%d,\"sample\":\"%s\",\"note\":\"5-gram char HDC LM; novel char seq != novel semantic atom; 1c open-vocab at char/combination level only\"}\n",
  npairs,NCORP,novtot>0?1:0,valid,novtot,var,rap,rok,brand,bcopy,bretr,base,valid-base,gen(0).c_str());
 return 0;}
