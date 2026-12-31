#include "core/sample_trace_presentation.h"
#include "core/sample_origin_presentation.h"
#include "core/split_fit_audit.h"
#include "split_group_audit_cases.h"
#include "split_window_audit_cases.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
using namespace cyxwiz::sample_trace;
static void Check(bool ok, const char* name) {
    if (!ok) { std::fprintf(stderr, "Failed: %s\n", name); std::exit(1); }
}
int main() {
    CheckSplitGroupAudit(Check);
    TestSplitWindowAudit();
    {
        cyxwiz::debug_prep::History h;
        h.whole=h.mapped=true;
        h.fill=4; h.strategy="mean"; h.normalize=8;
        h.total=4; h.width=1; h.fitted=h.train=3; h.validation=1;
        h.rows={{0,{2},{false}},{0,{4},{true}},{0,{6},{false}},{1,{1000},{false}}};
        h.columns.resize(1);
        auto& c=h.columns.front();
        c.normalized=c.observed_fill=true;
        c.mean=c.fill=4; c.contributors=2; c.deviation=std::sqrt(8./3.);
        auto f=CheckFit(h,0);
        Check(f.complete && f.fill==FitResult::Consistent && f.scale==FitResult::Consistent &&
              f.pooled.mean==336 && f.observed.count==2 && f.prepared.count==3,"train-only recomputation");
        h.rows[1].values[0]=c.fill=336;
        f=CheckFit(h,0);
        Check(f.fill==FitResult::Different && f.scale==FitResult::Different,"held-out outlier changes arithmetic");
        h.whole=false;
        Check(CheckFit(h,0).scale==FitResult::Unknown,"partial history cannot prove fit membership");
        h.whole=true; h.fitted=h.train=2; h.total=3;
        h.rows={{0,{16777216},{false}},{0,{16777219},{false}},{1,{123},{false}}};
        c.mean=16777218; c.deviation=2.;
        Check(CheckFit(h,0).scale==FitResult::Consistent,"normalize measures float loader values");
        h.rows.back().part=-1;
        Check(!CheckFit(h,0).complete && !CheckFit(h,1).complete,"reject inconsistent counts and absent fields");
    }
    using namespace cyxwiz::backward_history;
    BatchReceipt receipt;
    receipt.origin={ReaderKind::Image,64};
    receipt.rows={15,22,15};
    for (int i=0;i<35;++i)
        receipt.Add("Crop","Image","Image",[](size_t j) {return std::to_string(j);});
    for (auto kind : {ReaderKind::Sparse,ReaderKind::Sequence}) {
        const auto item=DescribeOrigin({kind,0,0},{4},0,0,false);
        Check(item.position=="5" && item.local_index=="4" && item.restart.starts_with("Check"),
              "one-based reader position and separate zero-based index");
    }
    const auto o=DescribeOrigin(receipt.origin,receipt.rows,2,receipt.steps.size(),true);
    Check(receipt.steps.size()==32 && receipt.origin.stages==35 && o.omitted &&
          o.coverage.find("33 to 35")!=std::string::npos, "bounded receipts count omitted stages");
    Check(o.draw=="67" && o.occurrence==2 && o.repeats==2 && o.local_index=="15","repeated draw identity");
    Check(!DescribeOrigin({},receipt.rows,3,0,false).available,"missing slot");
    Check(DescribeOrigin({},receipt.rows,0,32,true).coverage=="32 saved, total unknown","legacy coverage");
    Check(DescribeOrigin({ReaderKind::Table,0,1},receipt.rows,0,1,true).coverage=="1 of 1 stage","singular stage");
    Check(DescribeOrigin(receipt.origin,receipt.rows,1,32,false).coverage.starts_with("No decisions"),"absent receipt");
    receipt.rows.resize(256);
    receipt.steps.clear();
    receipt.Add("Token padding","Input","Output",[](size_t) {return std::string(600,'x');});
    Check(receipt.steps.front().decisions.size()==128 && receipt.steps.front().decisions[0].size()==512,"decision caps");
    std::vector<float> g(128, 0.01309f);
    g[0] = -.06231f;
    g[10] = 2.533e-7f;
    Check(Scale(g) == .06231f, "shared absolute scale");
    Check(Gradient(g,{16,10},16,0).complete(), "complete");
    Check(Gradient(g,{16,10},16,1).values[0] == g[10], "row-major");
    Check(Gradient(g,{16,10},16,12).values.size()==8, "partial");
    Check(Gradient(g,{16,10},16,13).values.empty(), "missing");
    Check(!Gradient(g,{16,10},15,0).width && !Gradient(g,{16,10},16,16).width, "mismatched axes");
    Check(!Gradient(g,{16,SIZE_MAX},16,2).width, "overflow");
    Check(Target({1,0,1},3,1,2)==0 && Target({0,1,1,0},2,0,2)==1, "labels");
    Check(Target({.3f,.7f},1,0,2)<0 && Target({1,1},1,0,2)<0 && Target({},0,0,2)<0, "unverified");
    auto prediction=Predict({1000,-1000},"softmax",1);
    Check(prediction.best==0 && prediction.surprise==2000, "stable cross entropy");
    Check(Predict({.2f,.8f},"probabilities",1).best==1, "probabilities");
    Check(Predict({1,2},"value",0).best<0 && Predict({1,2},"probabilities",0).best<0, "unsupported");
    Check(Point(1,0,2,8)==Hit::Choose && Point(29,0,30,8)==Hit::Validation &&
          Point(15,15,NAN,8)==Hit::Training, "aligned points");
    Facts a, b;
    Check(Compare(a,b).title=="Split capture unavailable", "legacy recording");
    a.available=b.available=true;
    a.dataset="A"; b.dataset="B"; a.membership="1"; b.membership="2";
    Check(Compare(a,b).title=="Rows cannot be aligned", "incompatible takes precedence");
    b.membership="1";
    Check(!Compare(a,b).matches, "same ordered roles on different sources");
    b.dataset="A";
    Check(Compare(a,b).matches, "matching split");
    b.membership="2";
    Check(Compare(a,b).title=="Assignments differ", "same data, different roles");
    b.membership.clear();
    b.evaluation_rows={0,1,2,3}; b.evaluation_parts={1,2,-1};
    Check(Compare(a,b).title=="Full split unverified" && Coverage(b)=="2 of 4", "partial fixed roles");
    b.dataset.clear();
    Check(Compare(a,b).title=="Rows cannot be aligned", "no identity");
    std::puts("Sample trace presentation passed");
}
