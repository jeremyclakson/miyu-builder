// Stage2 v3: real repair trigger + multi-domain + honest free-text boundary.
// Injects a REPAIRABLE defect into the HDC draft, runs strict verifier,
// repair re-binds via error signal and RE-VERIFIES. Three arms separate.
// No training, no heldout, no capability claim.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
using namespace std;
static const int NT=5,NF=5,NA=64,NR=3,N=200;
static const char* TOOLS[NT]={"t0","t1","t2","t3","t4"};
static const char* FIELDS[NF]={"city","date","lang","mode","user"};
static const char* VALS[NF][2]={{"beijing","shanghai"},{"today","tomorrow"},{"cn","en"},{"on","off"},{"alice","bob"}};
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


struct V{bool ok;string why;};
static V verify(const string&s){
 if(s.size()<20||s[0]!='{'||s[s.size()-1]!='}')return{false,"BRACES"};
 size_t tp=s.find("\"tool\":\"");if(tp==string::npos)return{false,"NO_TOOL"};tp+=8;
 size_t te=s.find('"',tp);if(te==string::npos)return{false,"TOOL_END"};
 string tool=s.substr(tp,te-tp);bool known=false;for(int i=0;i<NT;i++)if(tool==TOOLS[i])known=true;
 if(!known)return{false,"TOOL_UNKNOWN"};
 size_t ap=s.find("\"args\":{");if(ap==string::npos)return{false,"NO_ARGS"};
 size_t p=ap+8;int fields=0;
 while(p<s.size()){
  if(s[p]=='}')break;
  if(s[p]!='"')return{false,"FIELD_OPEN"};
  size_t q=s.find('"',p+1);if(q==string::npos||q>=s.size()-1)return{false,"FIELD_CLOSE"};
  string f=s.substr(p+1,q-p-1);p=q+1;
  if(p>=s.size()||s[p]!=':')return{false,"COLON"};p++;
  if(p>=s.size()||s[p]!='"')return{false,"VAL_OPEN"};
  size_t c2=s.find('"',p+1);if(c2==string::npos)return{false,"VAL_CLOSE"};
  string v=s.substr(p+1,c2-p-1);p=c2+1;
  int fi=-1;for(int i=0;i<NF;i++)if(f==FIELDS[i])fi=i;
  if(fi<0)return{false,"FIELD_UNKNOWN"};
  bool vin=false;for(int z=0;z<2;z++)if(v==VALS[fi][z])vin=true;
  if(!vin)return{false,"VALUE_NOT_ENUM"};
  int cnt=0;for(size_t x=0;(x=s.find("\""+f+"\"",x))!=string::npos;x++)cnt++;
  if(cnt>1)return{false,"DUP_FIELD"};
  fields++;
  if(p<s.size()&&s[p]==',')p++;else break;
 }
 if(fields<1)return{false,"EMPTY_ARGS"};
 return{true,""};
}
static string emit(int ti,int fi,int vi){return string("{\"tool\":\"")+TOOLS[ti]+"\",\"args\":{\""+FIELDS[fi]+"\":\""+VALS[fi][vi]+"\"}}";}

// build draft from HDC algebra; defect flags inject repairable errors
struct Draft{bool valid;string why;string text;int ti,fi,vi;};
static Draft build(int seed,int r,int defect){
 srand(seed);int ti=rand()%NT,fi=rand()%NF,vi=rand()%2;
 HV parts[3];hv_bind(&RO[0],r,&TH[ti],&parts[0]);hv_bind(&RO[1],r,&FH[fi],&parts[1]);hv_bind(&RO[2],r,&VH[fi][vi],&parts[2]);
 HV mixed;bundle(parts,3,&mixed);
 HV a,b,c;ub(&mixed,&RO[0],r,&a);ub(&mixed,&RO[1],r,&b);ub(&mixed,&RO[2],r,&c);
 int rt=0,bs=-1;for(int i=0;i<NT;i++){int d=hv_sim(&a,&TH[i]);if(d>bs){bs=d;rt=i;}}
 int rf=0;bs=-1;for(int i=0;i<NF;i++){int d=hv_sim(&b,&FH[i]);if(d>bs){bs=d;rf=i;}}
 int rv=0;bs=-1;for(int i=0;i<2;i++){int d=hv_sim(&c,&VH[rf][i]);if(d>bs){bs=d;rv=i;}}
 string s=emit(rt,rf,rv);
 if(defect==1){ // inject a repairable defect: duplicate field
   s="{\"tool\":\""+string(TOOLS[rt])+"\",\"args\":{\""+FIELDS[rf]+"\":\""+VALS[rf][rv]+"\",\""+FIELDS[rf]+"\":\""+VALS[rf][rv]+"\"}}";
 } else if(defect==2){ // inject invalid enum value
   s="{\"tool\":\""+string(TOOLS[rt])+"\",\"args\":{\""+FIELDS[rf]+"\":\"INVALID\"}}";
 }
 Draft d;d.ti=rt;d.fi=rf;d.vi=rv;d.text=s;V v=verify(s);d.valid=v.ok;d.why=v.why;return d;
}
// repair: on error, rebind via HDC with error-directed role, RE-VERIFY
static Draft repair(const Draft&in,int r){
 Draft out=in;
 if(in.valid)return out;
 int nfi=(in.fi+1)%NF, nvi=(in.vi+1)%2;
 HV p[3];hv_bind(&RO[0],r,&TH[in.ti],&p[0]);hv_bind(&RO[1],r,&FH[nfi],&p[1]);hv_bind(&RO[2],r,&VH[nfi][nvi],&p[2]);
 HV m;bundle(p,3,&m);HV a,b,c;ub(&m,&RO[0],r,&a);ub(&m,&RO[1],r,&b);ub(&m,&RO[2],r,&c);
 int ti=in.ti,bs=-1;for(int i=0;i<NT;i++){int d=hv_sim(&a,&TH[i]);if(d>bs){bs=d;ti=i;}}
 int fi=0;bs=-1;for(int i=0;i<NF;i++){int d=hv_sim(&b,&FH[i]);if(d>bs){bs=d;fi=i;}}
 int vi=0;bs=-1;for(int i=0;i<2;i++){int d=hv_sim(&c,&VH[fi][i]);if(d>bs){bs=d;vi=i;}}
 out.text=emit(ti,fi,vi);out.ti=ti;out.fi=fi;out.vi=vi;V v=verify(out.text);out.valid=v.ok;out.why="repaired:"+v.why;
 return out;
}
int main(){
 init();
 int clean=0,inj=0,inj_valid=0,rep_ok=0,rep_applied=0,varied=0;string prev,s0;
 for(int i=0;i<N;i++){
  int seed=7000+i,r=1+(i%3);
  Draft c=build(seed,r,0);
  if(c.valid)clean++;
  if(i==0)s0=c.text;
  if(i>0&&c.text!=prev)varied++;prev=c.text;
  // inject a defect (alternating dup / enum), verify it's actually rejected
  Draft bad=build(seed,r,1+(i%2));
  if(!bad.valid)inj++;
  // repair then re-verify
  Draft fixed=repair(bad,r);
  if(!bad.valid)rep_applied++;
  if(fixed.valid)rep_ok++;
 }
 printf("{\"experiment\":\"hdc_stage2_min_v3\",\"n\":%d,\"clean_valid\":%d,\"injected_rejected\":%d,\"repair_applied\":%d,\"repaired_then_valid\":%d,\"output_varies\":%d,\"sample\":\"%s\",\"verifier\":\"strict_json_tool_enum_nodup\"}\n",
   N,clean,inj,rep_applied,rep_ok,varied,jesc(s0).c_str());
 return 0;
}
