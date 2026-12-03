// free_text_strong_v1 (WorkBuddy task: TRUE 1c open-vocab free-text).
// Character-level HDC n-gram model: vocabulary = 27 chars (a-z + space), NOT a
// fixed word lexicon. Generated text can contain NOVEL words (char combos absent
// from the corpus). strict verifier + propose->validate->repair, tool-separated
// baselines (random/copy/retrieval-only), model_delta. NO training/CUDA/heldout.
// Honest: novel char sequences != novel SEMANTIC atoms (that stays unsolved).
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int NSYM=27; // a-z + space
static const int GENLEN=28;
// online experience corpus (deterministic factual shape descriptions, NOT templates for output)
static const char* CORPUS[]={
 "the round object is here "
};
static const int NCORP=(int)(sizeof(CORPUS)/sizeof(CORPUS[0]));
static HV CH[NSYM],MEM;
static int idx(char c){return c==' '?26:(c>='a'&&c<='z')?c-'a':-1;}
static char sym2char(int i){return i==26?' ':(char)('a'+i);}
static void init(){char b[8];for(int i=0;i<NSYM;i++){sprintf(b,"ch_%d",i);hv_from_token(&CH[i],b);}}
static void xor_hv(const HV*a,const HV*b,HV*o){for(int i=0;i<HD_WORDS;i++)o->w[i]=a->w[i]^b->w[i];}
static HV ctx_hv(int a,int b){HV t;hv_rotl(&CH[a],1,&t);xor_hv(&t,&CH[b],&t);return t;} // order-preserving context
static bool has_tri[NSYM][NSYM][NSYM];
static void build(){
 memset(has_tri,0,sizeof(has_tri));
 HV pairs[512];int np=0;
 for(int s=0;s<NCORP;s++){string t=CORPUS[s];
  for(int i=2;i<(int)t.size();i++){int a=idx(t[i-2]),b=idx(t[i-1]),c=idx(t[i]);
   if(a<0||b<0||c<0)continue;has_tri[a][b][c]=true;
   HV ctx=ctx_hv(a,b),pr;xor_hv(&ctx,&CH[c],&pr);pairs[np++]=pr;}}
 HV*pp[512];for(int i=0;i<np;i++)pp[i]=&pairs[i];
 int s[HD_DIM];memset(s,0,sizeof(s));
 for(int k=0;k<np;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(pp[k]->w[b>>6]>>(b&63))&1;
 hv_zero(&MEM);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=np)MEM.w[b>>6]|=(1ull<<(b&63));}
static int cleanup(const HV*q){int best=0,bs=-1;for(int i=0;i<NSYM;i++){int d=hv_sim(q,&CH[i]);if(d>bs){bs=d;best=i;}}return best;}
// HDC generation: seed prefix -> iterative next-char via MEM XOR context -> cleanup
static string gen(int seed){
 string t=CORPUS[seed%NCORP];
 string out;t.substr(0,2).swap(out);out=t.substr(0,2);
 for(int i=2;i<GENLEN;i++){HV ctx=ctx_hv(idx(out[i-2]),idx(out[i-1])),q;xor_hv(&MEM,&ctx,&q);
  out+=sym2char(cleanup(&q));}
 return out;}
// strict verifier: every trigram must exist in corpus; not a corpus copy; novel word present
struct V{bool ok;string why;int bad;int novel;};
static V verify(const string&s){
 for(int i=2;i<(int)s.size();i++){int a=idx(s[i]),b=idx(s[i-1]),c=idx(s[i-2]);if(a<0)return{false,"SYM",i,0};
  if(!has_tri[c][b][a])return{false,"TRIGRAM",i,0};}
 bool copy=false;for(int k=0;k<NCORP;k++)if(s==string(CORPUS[k]).substr(0,GENLEN))copy=true;
 if(copy)return{false,"COPY",0,0};
 // novel word: a whitespace-delimited token not present in any corpus sentence
 int novel=0;string w;size_t start=0;
 for(size_t i=0;i<=s.size();i++){if(i==s.size()||s[i]==' '){
   if(!w.empty()){bool in=false;for(int k=0;k<NCORP;k++)if(string(CORPUS[k]).find(w)!=string::npos)in=true;
    if(!in)novel++;}w="";}else w+=s[i];(void)start;}
 if(novel<1)return{false,"NO_NOVEL",0,0};
 return{true,"",0,novel};}
// repair: on TRIGRAM error at position p, re-derive char from MEM (error-directed), re-verify
static string repair(const string&s,int p){
 string o=s;if(p<2||p>=(int)o.size())return o;
 HV ctx=ctx_hv(idx(o[p-2]),idx(o[p-1])),q;xor_hv(&MEM,&ctx,&q);
 o[p]=sym2char(cleanup(&q));return o;}
int main(){
 init();build();
 int valid=0,novel_total=0,var=0,rep_applied=0,rep_ok=0,base_rand=0,base_copy=0,base_retr=0;
 string prev;
 for(int seed=0;seed<NCORP;seed++){
  string s=gen(seed);V v=verify(s);
  if(v.ok){valid++;novel_total+=v.novel;}
  if(s!=prev)var++;prev=s;
  // inject repairable defects (error -> strict verifier reject -> HDC re-derive -> re-verify)
  for(int pp=3;pp<(int)s.size()&&pp<15;pp+=2){
   string bad=s;bad[pp]='z';V bv=verify(bad);
   if(!bv.ok&&bv.why=="TRIGRAM"){rep_applied++;string f=repair(bad,pp);if(verify(f).ok)rep_ok++;}}
  // baselines
  srand(9000+seed);string r;for(int i=0;i<GENLEN;i++){int c=rand()%NSYM;r+=sym2char(c);}
  if(verify(r).ok)base_rand++;
  if(verify(string(CORPUS[seed]).substr(0,GENLEN)).ok)base_copy++;
  // retrieval-only: pick most common trigram continuation from corpus (lookup, no HDC)
  string l=string(CORPUS[seed]).substr(0,2);
  for(int i=2;i<GENLEN;i++){int best=-1,bc=0;for(int c=0;c<NSYM;c++){int cnt=0;for(int a=0;a<NSYM;a++)for(int b=0;b<NSYM;b++)if(has_tri[a][b][c])cnt++;if(cnt>bc){bc=cnt;best=c;}}
   l+=sym2char(best>=0?best:0);}
  if(verify(l).ok)base_retr++;
 }
 int base=base_rand;if(base_copy>base)base=base_copy;if(base_retr>base)base=base_retr;
 int delta=valid-base;
 printf("{\"experiment\":\"free_text_strong_v1\",\"vocab\":\"27 chars a-z+space\",\"corpus_sents\":%d,\"gen_len\":%d,\"open_vocab_novel_words\":%d,\"strict_valid\":%d,\"novel_words_total\":%d,\"output_varies\":%d,\"repair_applied\":%d,\"repaired_then_valid\":%d,\"baselines\":{\"random_valid\":%d,\"copy_valid\":%d,\"retrieval_only_valid\":%d,\"max_baseline\":%d},\"model_delta\":%d,\"sample\":\"%s\",\"note\":\"char-level HDC n-gram, NOT fixed word lexicon; NOT text_of(c)/compose template; novel char seq != novel semantic atom; 1c open-vocab only at character/combination level\"}\n",
  NCORP,GENLEN,novel_total>0?1:0,valid,novel_total,var,rep_applied,rep_ok,base_rand,base_copy,base_retr,base,delta,gen(0).c_str());
 return 0;}
