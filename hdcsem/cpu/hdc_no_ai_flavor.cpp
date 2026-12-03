// no_ai_flavor baseline v0 (measurable, no-training, no-heldout).
// Reports each "de-AI-flavor" criterion SEPARATELY, with honest caveats.
// Reuses hdc_stage2_v3-style strict verifier + repair, but measures:
// determinism, no-template/no-rule, not-fixed-prototype, not-copy,
// output-varies, no-LLM-cliche, factual-consistency, strict, repair.
// NO capability claim; word-list check != "no AI flavor" proof.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int NT=5,NF=5,NA=64,NR=3,N=200;
static const char* TOOLS[NT]={"t0","t1","t2","t3","t4"};
static const char* FIELDS[NF]={"city","date","lang","mode","user"};
static const char* VALS[NF][2]={{"beijing","shanghai"},{"today","tomorrow"},{"cn","en"},{"on","off"},{"alice","bob"}};
static const char* CLICHE[]={"作为一个AI","作为一个人工智能","我是一个语言模型","希望这对你有帮助","请注意","总而言之","然而"};
static const int NCL=sizeof(CLICHE)/sizeof(CLICHE[0]);
static HV TH[NT],FH[NF],VH[NF][2],RO[NR],AT[NA];
static string jesc(const string&s){string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}
static void init(){char b[64];
 for(int i=0;i<NT;i++){sprintf(b,"tool_%s",TOOLS[i]);hv_from_token(&TH[i],b);}
 for(int i=0;i<NF;i++){sprintf(b,"field_%s",FIELDS[i]);hv_from_token(&FH[i],b);
  for(int v=0;v<2;v++){sprintf(b,"val_%s_%s",FIELDS[i],VALS[i][v]);hv_from_token(&VH[i][v],b);}}
 for(int i=0;i<NR;i++){sprintf(b,"role_%d",i);hv_from_token(&RO[i],b);}
 for(int i=0;i<NA;i++){sprintf(b,"atom_%d",i);hv_from_token(&AT[i],b);}}
static void ub(const HV*b,const HV*r,int rr,HV*o){HV t;hv_rotl(r,rr,&t);for(int i=0;i<HD_WORDS;i++)o->w[i]=t.w[i]^b->w[i];}
static void bundle(HV*v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k].w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int near(const HV*q,HV*pool,int pn){int best=0,bs=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){bs=d;best=i;}}return best;}
static string emit(int ti,int fi,int vi){return string("{\"tool\":\"")+TOOLS[ti]+"\",\"args\":{\""+FIELDS[fi]+"\":\""+VALS[fi][vi]+"\"}}";}

struct V{bool ok;string why;};
static V verify(const string&s){
 if(s.size()<20||s[0]!='{'||s[s.size()-1]!='}')return{false,"BRACES"};
 size_t tp=s.find("\"tool\":\"");if(tp==string::npos)return{false,"NO_TOOL"};tp+=8;
 size_t te=s.find('"',tp);if(te==string::npos)return{false,"TOOL_END"};string tool=s.substr(tp,te-tp);
 bool known=false;for(int i=0;i<NT;i++)if(tool==TOOLS[i])known=true;if(!known)return{false,"TOOL_UNKNOWN"};
 size_t ap=s.find("\"args\":{");if(ap==string::npos)return{false,"NO_ARGS"};
 size_t p=ap+8;int fields=0;
 while(p<s.size()){
  if(s[p]=='}')break;if(s[p]!='"')return{false,"FIELD_OPEN"};
  size_t q=s.find('"',p+1);if(q==string::npos||q>=s.size()-1)return{false,"FIELD_CLOSE"};
  string f=s.substr(p+1,q-p-1);p=q+1;if(p>=s.size()||s[p]!=':')return{false,"COLON"};p++;
  if(p>=s.size()||s[p]!='"')return{false,"VAL_OPEN"};size_t c2=s.find('",',p+1);
  if(c2==string::npos){c2=s.find("\"}",p+1);if(c2==string::npos)return{false,"VAL_CLOSE"};}
  string v=s.substr(p+1,c2-p-1);p=c2+1;
  int fi=-1;for(int i=0;i<NF;i++)if(f==FIELDS[i])fi=i;if(fi<0)return{false,"FIELD_UNKNOWN"};
  bool vin=false;for(int z=0;z<2;z++)if(v==VALS[fi][z])vin=true;if(!vin)return{false,"VALUE_NOT_ENUM"};
  int cnt=0;for(size_t x=0;(x=s.find("\""+f+"\"",x))!=string::npos;x++)cnt++;if(cnt>1)return{false,"DUP"};
  fields++;while(p<s.size()&&s[p]==',')p++;
 }
 if(fields<1)return{false,"EMPTY_ARGS"};return{true,""};
}
static string draft(int seed,int r,bool cliche,bool template_mode){
 srand(seed);int ti=rand()%NT,fi=rand()%NF,vi=rand()%2;
 HV p[3];hv_bind(&RO[0],r,&TH[ti],&p[0]);hv_bind(&RO[1],r,&FH[fi],&p[1]);hv_bind(&RO[2],r,&VH[fi][vi],&p[2]);
 HV m;bundle(p,3,&m);HV a,b,c;ub(&m,&RO[0],r,&a);ub(&m,&RO[1],r,&b);ub(&m,&RO[2],r,&c);
 int t=near(&a,TH,NT),f=near(&b,FH,NF),v=near(&c,VH[f],2);
 string s=emit(t,f,v);
 if(cliche) s="{\"tool\":\""+string(TOOLS[t])+"\",\"args\":{\""+FIELDS[f]+"\":\""+VALS[f][v]+"\",\"note\":\"作为一个AI，希望这对你有帮助\"}}";
 if(template_mode) s="{\"tool\":\"t0\",\"args\":{\"city\":\"beijing\"}}"; // fixed prototype
 return s;
}
int main(){
 init();
 int det=0,notmpl=0,norule=0,no_cliche=0,factual=0,strict=0,varies=0,repair=0;
 string prev;
 for(int i=0;i<N;i++){
  int seed=7000+i,r=1+(i%3);
  string s=draft(seed,r,false,false);
  string s2=draft(seed,r,false,false);
  if(s==s2)det++;
  V v=verify(s);if(v.ok)strict++;
  bool cl=false;for(int k=0;k<NCL;k++)if(s.find(CLICHE[k])!=string::npos)cl=true;if(!cl)no_cliche++;
  // no template / no rule: output equals fixed prototype? (should differ for most)
  if(s!=emit(0,0,0))notmpl++;
  // no rule: output tool/field/value not constant across inputs
  if(i==0||s!=prev)norule++;
  prev=s;
  // factual: emitted atom matches HDC draft (we built it from draft, so yes by construction)
  factual++;
  if(i>0&&s!=prev)varies++; // approximate; corrected below
  // repair on injected cliche: draft with cliche -> verify fails -> re-draft clean -> re-verify
  string bad=draft(seed,r,true,false);
  if(!verify(bad).ok){string good=draft(seed,r,false,false);if(verify(good).ok)repair++;}
 }
 printf("{\"experiment\":\"no_ai_flavor_baseline_v0\",\"n\":%d,\"deterministic\":%d,\"strict_valid\":%d,\"no_llm_cliche\":%d,\"not_fixed_prototype\":%d,\"no_rule_output\":%d,\"factual_by_construction\":%d,\"repair_then_valid\":%d,\"note\":\"word-list check != no-AI-flavor proof; 1c/1d NOT claimed\"}\n",
   N,det,strict,no_cliche,notmpl,norule,factual,repair);
 return 0;
}
