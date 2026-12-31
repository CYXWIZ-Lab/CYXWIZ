// Checks saved result traversal, branch sums, ambiguity, failure evidence and compact rendering.
#include "gui/panels/studio_debugger_trace.h"
#include "core/backward_history.h"
#include <imgui.h>
#include <chrono>
#include <iostream>
#include <limits>
#include <string_view>

using namespace cyxwiz;
namespace rt=result_trace;
namespace bh=backward_history;

int main(int argc, char** argv) {
    int errors=0;
    auto check=[&](bool ok,const char* what) {
        if (!ok) { ++errors; std::cerr<<what<<'\n'; }
    };
    StudioRecording g;
    g.nodes={{1,0,"Wide",{{1,10,0}}},{2,0,"Deep",{{1,20,0}}},
             {3,0,"Join",{{0,31,0},{0,32,0},{1,30,0}}},
             {4,0,"Left",{{0,41,0}}},{5,0,"Right",{{0,51,0}}}};
    g.edges={{1,10,3,31,0},{2,20,3,32,0},{3,30,4,41,0},{3,30,5,51,0}};
    bh::Pass pass;
    pass.epoch=1; pass.run="run"; pass.rows={18,29}; pass.batch=1;
    auto add=[&](int id,int pin,bool input,int source,int output,int slot,size_t width,float value) {
        auto& e=pass.events.emplace_back();
        e.name=g.Find(id)->name;
        e.node=id; e.pin=pin; e.source=source; e.output=output; e.slot=slot;
        e.input=input; e.axis=1; e.shape={2,width}; e.count=2*width;
        e.values.assign(e.count,value);
        e.op=id==3?"Concatenate":"Dense";
    };
    add(4,41,true,3,30,0,5,1.f);
    add(5,51,true,3,30,0,5,-.25f);
    add(3,30,false,-1,-1,0,5,.75f);
    add(3,31,true,1,10,0,3,.75f);
    add(3,32,true,2,20,1,2,.75f);
    add(1,10,false,-1,-1,0,3,.75f);
    add(2,20,false,-1,-1,0,2,.75f);
    auto make=[&]{return rt::Training(g,pass,1,2,4);};
    auto t=make();
    auto steps=rt::Steps(t,&pass,t.start);
    check(steps.size()==4 && !steps[0].reason.empty() && steps[1].reason.empty() &&
          steps[1].target==rt::Point{6,1,2},"join, second slice at second slot");
    for (size_t k=0;k<5;++k) {
        auto a=rt::Steps(t,&pass,{2,k,3});
        check(a[k<3?0:1].target.element==(k<3?k:k-3) && a[k<3?0:1].reason.empty() &&
              !a[k<3?1:0].reason.empty(),"slice boundaries");
    }
    auto markers=rt::Path(t,&pass,t.start);
    check(markers==std::vector<bool>({false,true,true,true}),"exact path and fan-out");
    auto skips=g;
    skips.edges.push_back({1,10,4,43,0});
    skips.edges.push_back({1,10,5,53,0});
    const auto routed=rt::Training(skips,pass,1,2,4);
    check(routed.lanes==2 && routed.wires[4].lane!=routed.wires[5].lane,
          "overlapping skip connections have separate lanes");
    auto sum=bh::CheckBranch(pass,2,9,{0,1});
    check(sum && sum->matches && sum->residual==0,"pin contributions");
    pass.events[6].values.resize(3);
    check(!rt::Steps(make(),&pass,t.start)[1].reason.empty(),"partial row");
    pass.events[6].values.resize(4,.75f);
    pass.events.push_back(pass.events[6]);pass.events.back().call=2;
    check(rt::Steps(make(),&pass,t.start)[1].reason=="Ambiguous call","repeated producer");
    pass.events.pop_back();
    pass.truncated=true;
    check(rt::Steps(make(),&pass,t.start)[1].reason=="Incomplete pass","truncated history");
    pass.truncated=false;
    pass.events[4].source=1;
    check(!rt::Steps(make(),&pass,t.start)[1].reason.empty(),"wrong endpoint");
    pass.events[4].source=2;
    g.edges.push_back({1,10,3,32,0});
    check(!rt::Steps(make(),&pass,t.start)[1].reason.empty(),"multiple incoming connections");
    g.edges.pop_back();
    check(make().ports[2].saved==5 && rt::Training(g,pass,9,2,4).start.port==rt::none,"invalid slot");
    rt::Trace f;
    f.ports.resize(3);
    for (size_t i=0;i<3;++i) {
        auto& p=f.ports[i];
        p.name="Add";p.node=1;p.call=1;p.pin=int(i);p.input=i!=2;
        p.layer=0;p.width=p.saved=4;p.op="Add";p.shape={1,4};
    }
    auto read=[](rt::Point v) -> std::optional<float> {
        return v.port==2 && v.element==3?std::numeric_limits<float>::quiet_NaN():.5f;
    };
    check(!rt::Observe(f,nullptr,{2,0,1},read),"finite control");
    auto fault=rt::Observe(f,nullptr,{2,3,1},read);
    check(fault && fault->complete && !fault->upstream && fault->inputs.size()==2,"first observation at 3");
    f.ports[1].saved=3;
    fault=rt::Observe(f,nullptr,{2,3,1},read);
    check(fault && !fault->complete,"missing contributor");
    f.ports[1].saved=4;
    fault=rt::Observe(f,nullptr,{2,3,1},[](rt::Point p){return p.port==0?0.f:std::numeric_limits<float>::infinity();});
    check(fault && fault->upstream,"non-finite upstream");
    f.ports[1].call=2;
    fault=rt::Observe(f,nullptr,{2,3,1},read);
    check(fault && !fault->complete,"absent input on the selected invocation");
    // A captured classifier can be inspected independently of the training batch.
    LayerCaptureOptions options;
    g.project=options.selection.project="test";
    g.revision=options.selection.revision=41;
    std::vector<CapturedLayer> layers(2);
    float raw[]={1.f,2.f,3.f,4.f};
    const Tensor tensor({2,2},raw,DataType::Float32);
    layers[0].node_id=3;
    layers[0].node_name="Join";
    layers[0].ports={{true,30,"output",{}}};
    layers[0].tensors={{CapturedTensorRole::Output,"output",tensor}};
    layers[1].node_id=4;
    layers[1].node_name="Left";
    layers[1].ports={{false,41,"input",{}},{true,42,"output",{}}};
    layers[1].tensors={{CapturedTensorRole::Input,"input",tensor},{CapturedTensorRole::Output,"output",tensor}};
    g.nodes[3].pins.push_back({1,42,0});
    LayerCapture capture(options,layers,0,0);
    const auto fixed=rt::Fixed(g,capture,2,1,1);
    check(fixed.start==rt::Point{2,1,4} && fixed.ports[2].width==2,"fixed selection");
    check(rt::Fixed(g,capture,2,1,1,0,30).start==rt::Point{0,1,3},"explicit non-final head");
    check(rt::Fixed(g,capture,2,1,1,0,42).start.port==rt::none,"never substitute the final head");
    check(rt::Steps(fixed,nullptr,fixed.start).front().reason=="Select the local pin","no Dense shortcut");
    check(rt::Steps(fixed,nullptr,{1,1,4}).front().target==rt::Point{0,1,3},"fixed source pin");
    ++g.revision;
    check(rt::Fixed(g,capture,2,1,1).wires.empty(),"fixed revision mismatch");
    --g.revision;
    layers.insert(layers.begin(),layers.front());
    layers[1].invocation=1;
    LayerCapture repeated(options,layers,0,0);
    const auto repeatedTrace=rt::Fixed(g,repeated,2,1,1);
    check(rt::Steps(repeatedTrace,nullptr,{2,1,4}).front().reason=="Ambiguous call","identical repeated values");
    rt::State s;
    s.trace=t;s.selected=t.start;
    s.Go(steps[1].target);
    check(s.history.size()==1 && s.history.back()==t.start,"exact history");
    s.Go(t.start,false);
    TrainingRunRecord record;
    record.run_id=pass.run;
    const rt::Context ctx{record,1,g,&pass,nullptr,nullptr,{},{}};
    ImGui::CreateContext();
    auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;io.DisplaySize={1600,1100};
    unsigned char* pixels=nullptr; int width=0,height=0;
    io.Fonts->GetTexDataAsRGBA32(&pixels,&width,&height);
    for (float dock:{320.f,384.f,720.f,1150.f}) {
        for (bool beside:{false,true}) {
            ImGui::NewFrame();
            ImGui::SetNextWindowSize({dock,940});
            ImGui::Begin("Trace");
            rt::Draw(s,ctx,false,beside);
            if (beside) rt::Draw(s,ctx,true,true);
            ImGui::End();
            ImGui::Render();
            check(s.value==.75f && s.selected==t.start && s.page.size()==5,"selected row and layout");
        }
    }
    rt::State evaluation;
    evaluation.trace=fixed;
    evaluation.selected=fixed.start;
    const rt::Context evaluationCtx{record,1,g,nullptr,&capture,nullptr,{},{}};
    ImGui::NewFrame();
    ImGui::Begin("Fixed");
    rt::Draw(evaluation,evaluationCtx,true,true);
    ImGui::End();
    ImGui::Render();
    check(evaluation.value==4.f && evaluation.page.size()==2,"fixed item page and offset");
    if (argc==2 && std::string_view(argv[1])=="--profile") {
        // Time inspection of retained data separately from recording or training.
        StudioRecording chain;
        chain.project="profile"; chain.revision=1;
        bh::Pass batch;
        batch.run=record.run_id; batch.epoch=1; batch.rows={1,2};
        for (int id=1;id<=96;++id) {
            chain.nodes.push_back({id,0,"ReLU",{{0,2*id,0},{1,2*id+1,0}}});
            if (id>1) chain.edges.push_back({id-1,2*id-1,id,2*id,0});
        }
        for (int id=96;id>0;--id) for (bool input:{false,true}) {
            auto& e=batch.events.emplace_back();
            e.node=e.module=id; e.pin=2*id+!input; e.name=e.op="ReLU"; e.input=input;
            if (input && id>1) { e.source=id-1; e.output=2*id-1; }
            e.shape={2,64}; e.count=128; e.values.assign(128,.25f);
        }
        const rt::Context bench{record,1,chain,&batch,nullptr,nullptr,[&]{return chain;},[](int){}};
        rt::State view;
        auto draw=[&](bool open) {
            if (open) {
                view=rt::State{};
                view.trace=rt::Training(chain,batch,1,0,1);
                view.selected=view.trace.start;
            }
            ImGui::NewFrame();
            ImGui::SetNextWindowSize({1180,920});
            ImGui::Begin("Profile");
            rt::Draw(view,bench,false,false);
            ImGui::End();
            ImGui::Render();
        };
        draw(true);
        for (bool open:{true,false}) {
            const auto start=std::chrono::steady_clock::now();
            for (int frame=0;frame<100;++frame) draw(open);
            const auto elapsed=std::chrono::steady_clock::now()-start;
            std::cout<<(open?"Open":"Cached")<<" 96 nodes, mean "
                     <<std::chrono::duration<double,std::micro>(elapsed).count()/100<<" us\n";
        }
        check(view.value==.25f && std::count(view.marks.begin(),view.marks.end(),true)==95,
              "profile inspected all 95 connections");
    }
    ImGui::DestroyContext();
    if (!errors) std::cout<<"Result trace checks passed\n";
    return errors?1:0;
}
