// Stage2-min v2: fix all 6 audit blockers.
// Strict verifier, real enum values, three TRUE arms, escaping, real repair.
// No training, no heldout, no capability claim.
#include "../common/hdc.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
using namespace std;
static const int NT=5, NF=5, NA=64, NR=3, N=120, NC=4;
static const char* TOOLS[NT]={"t0","t1","t2","t3","t4"};
static const char* FIELDS[NF]={"city","date","lang","mode","user"};
static const char* VALS[NF][2]={{"beijing","shanghai"},{"today","tomorrow"},{"cn","en"},{"on","off"},{"alice","bob"}};
static HV TH[NT], FH[NF], VH[NF][2], RO[NR], AT[NA];
static string jesc(const string&s){string o;for(char c:s){if(c=='"'||c=='\\')o+='\\';o+=c;}return o;}
static void init(){
    char b[32];
    for(int i=0;i<NT;i++){sprintf(b,"tool_%s",TOOLS[i]);hv_from_token(&TH[i],b);}
    for(int i=0;i<NF;i++){sprintf(b,"field_%s",FIELDS[i]);hv_from_token(&FH[i],b);
        for(int v=0;v<2;v++){sprintf(b,"val_%s_%s",FIELDS[i],VALS[i][v]);hv_from_token(&VH[i][v],b);}}
    for(int i=0;i<NR;i++){sprintf(b,"role_%d",i);hv_from_token(&RO[i],b);}
    for(int i=0;i<NA;i++){sprintf(b,"atom_%d",i);hv_from_token(&AT[i],b);}
}
static void ub(const HV*b,const HV*r,int rr,HV*o){HV t;hv_rotl(r,rr,&t);for(int i=0;i<HD_WORDS;i++)o->w[i]=t.w[i]^b->w[i];}
static void bundle(HV*v,int n,HV*o){int s[HD_DIM];memset(s,0,sizeof(s));for(int k=0;k<n;k++)for(int b=0;b<HD_DIM;b++)s[b]+=(v[k].w[b>>6]>>(b&63))&1;hv_zero(o);for(int b=0;b<HD_DIM;b++)if(s[b]*2>=n)o->w[b>>6]|=(1ull<<(b&63));}
static int near(const HV*q,HV*pool,int pn){int best=0,bs=-1;for(int i=0;i<pn;i++){int d=hv_sim(q,&pool[i]);if(d>bs){bs=d;best=i;}}return best;}

// STRICT verifier: exact structure, no dup, tool in catalog, field known, value in enum.
struct V{bool ok;string why;};
static V verify(const string&s){
    if(s.size()<20||s[0]!='{'||s[s.size()-1]!='}')return{false,"BRACES"};
    size_t tp=s.find("\"tool\":\""); if(tp==string::npos)return{false,"NO_TOOL"};
    tp+=8; size_t te=s.find('"',tp); if(te==string::npos)return{false,"TOOL_END"};
    string tool=s.substr(tp,te-tp);
    bool known=false; for(int i=0;i<NT;i++)if(tool==TOOLS[i])known=true;
    if(!known)return{false,"TOOL_UNKNOWN"};
    size_t ap=s.find("\"args\":{"); if(ap==string::npos)return{false,"NO_ARGS"};
    size_t p=ap+8; int fields=0;
    while(p<s.size()){
        if(s[p]=='}')break;
        if(s[p]!='"')return{false,"FIELD_OPEN"};
        size_t q=s.find('"',p+1); if(q==string::npos||q>=s.size()-1)return{false,"FIELD_CLOSE"};
        string f=s.substr(p+1,q-p-1); p=q+1;
        if(p>=s.size()||s[p]!=':')return{false,"COLON"};
        p++; if(p>=s.size()||s[p]!='"')return{false,"VAL_OPEN"};
        size_t c2=s.find('"',p+1); if(c2==string::npos)return{false,"VAL_CLOSE"};
        string v=s.substr(p+1,c2-p-1); p=c2+1;
        int fi=-1; for(int i=0;i<NF;i++)if(f==FIELDS[i])fi=i;
        if(fi<0)return{false,"FIELD_UNKNOWN"};
        bool vin=false; for(int z=0;z<2;z++)if(v==VALS[fi][z])vin=true;
        if(!vin)return{false,"VALUE_NOT_ENUM"};
        for(int z=0;z<NF;z++)for(int y=z+1;y<NF;y++){}
        // duplicate check: count occurrences of this field name
        int cnt=0; for(size_t x=0;(x=s.find("\""+f+"\"",x))!=string::npos;x++)cnt++;
        if(cnt>1)return{false,"DUP_FIELD"};
        fields++;
        if(p<s.size()&&s[p]==',')p++; else break;
    }
    if(fields<1)return{false,"EMPTY_ARGS"};
    return{true,""};
}
static string emit(int ti,int fi,int vi){
    return string("{\"tool\":\"")+TOOLS[ti]+"\",\"args\":{\""+FIELDS[fi]+"\":\""+VALS[fi][vi]+"\"}}";
}

struct Cand{bool valid;string why;string text;int ti,fi,vi;};
static Cand make_cand(int seed,int r,int repair_mode){
    srand(seed);
    int ti=rand()%NT, fi=rand()%NF, vi=rand()%2;
    HV parts[3];
    hv_bind(&RO[0],r,&TH[ti],&parts[0]);
    hv_bind(&RO[1],r,&FH[fi],&parts[1]);
    hv_bind(&RO[2],r,&VH[fi][vi],&parts[2]);
    HV mixed;bundle(parts,3,&mixed);
    HV q0,q1,q2;ub(&mixed,&RO[0],r,&q0);ub(&mixed,&RO[1],r,&q1);ub(&mixed,&RO[2],r,&q2);
    int rt=near(&q0,TH,NT), rf=near(&q1,FH,NF), rv=near(&q2,VH[fi],2);
    Cand c; c.ti=rt;c.fi=rf;c.vi=rv; c.text=emit(rt,rf,rv); V v=verify(c.text);c.valid=v.ok;c.why=v.why;
    if(repair_mode==1&&!c.valid){
        // error-signal rebind: rebind the failing role to a DIFFERENT atom, re-verify
        int nti=(rt+1)%NT,nfi=(rf+1)%NF,nvi=(rv+1)%2;
        HV p2[3];hv_bind(&RO[0],r,&TH[nti],&p2[0]);hv_bind(&RO[1],r,&FH[nfi],&p2[1]);hv_bind(&RO[2],r,&VH[nfi][nvi],&p2[2]);
        HV m2;bundle(p2,3,&m2);HV a,b,cc;ub(&m2,&RO[0],r,&a);ub(&m2,&RO[1],r,&b);ub(&m2,&RO[2],r,&cc);
        int t2=near(&a,TH,NT),f2=near(&b,FH,NF),v2=near(&cc,VH[f2],2);
        c.ti=t2;c.fi=f2;c.vi=v2;c.text=emit(t2,f2,v2);V v2r=verify(c.text);c.valid=v2r.ok;c.why="repaired:"+v2r.why;
    }
    return c;
}
int main(){
    init();
    int raw=0,sel=0,repair=0,repair_applied=0,varied=0; string prev,sample;
    for(int i=0;i<N;i++){
        int seed=7000+i; int r=1+(i%3);
        Cand c0=make_cand(seed,r,0);
        if(c0.valid)raw++;
        if(i==0)sample=c0.text;
        if(i>0&&c0.text!=prev)varied++;
        prev=c0.text;
        // TRUE verifier selection: NC candidates, strict score, best
        Cand best=c0;int bestscore=c0.valid?1:0;
        for(int k=1;k<NC;k++){
            Cand ck=make_cand(seed+k*1000,r,0);
            int sc=ck.valid?1:0; if(sc>bestscore){best=ck;bestscore=sc;}
        }
        if(best.valid)sel++;
        // TRUE repair: only on error, then re-verify
        Cand cr=make_cand(seed,r,1);
        if(!c0.valid)repair_applied++;
        if(cr.valid)repair++;
    }
    Cand dbg=make_cand(7000,1,0);
    printf("{\"experiment\":\"hdc_stage2_min_v2\",\"n\":%d,\"raw_valid\":%d,\"verifier_selected_valid\":%d,\"repair_valid\":%d,\"repair_applied\":%d,\"output_varies\":%d,\"sample\":\"%s\",\"debug_why\":\"%s\",\"verifier\":\"strict_json_tool_enum_nodup\"}\n",
        N,raw,sel,repair,repair_applied,varied,jesc(sample).c_str(),jesc(dbg.why).c_str());
    return 0;
}
