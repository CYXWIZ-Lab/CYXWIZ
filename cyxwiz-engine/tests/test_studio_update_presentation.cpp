#include "core/studio_update_presentation.h"
#include <cmath>
#include <iostream>
#include <cstdlib>

using namespace cyxwiz::studio_update;
static void Check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
int main() {
    Step s;
    s.run="recording"; s.epoch=3; s.batch=s.last_batch=1; s.before_step=22; s.after_step=23;
    s.lr=.005; s.optimizer="Adam"; s.beta1=.9; s.beta2=.999; s.epsilon=1.e-8;
    Parameter p;
    p.module=0; p.name="layer0.weight"; p.node=4; p.shape={1,2}; p.step=23;
    p.before={.1086311f,.5f}; p.after={.1110385f,.5f}; p.applied=p.gradient={.01843462f,0};
    p.first={-.03338062f,0}; p.second={9.37e-5f,0};
    Check(Matches(s,p,"recording",3,{4}),"valid identity");
    Check(!Matches(s,p,"other",3,{4})&&!Matches(s,p,"recording",2,{4})&&
          !Matches(s,p,"recording",3,{2}),"wrong run, epoch or module");
    s.after_step=33;
    Check(!Matches(s,p,"recording",3,{4}),"multi-step interval");
    s.after_step=23;
    auto& a=s.branches[p.name];
    a.module=0; a.node=4; a.shape=p.shape;
    a.heads.resize(2);
    auto& x=a.heads[0];auto& y=a.heads[1];
    x.loss=6; y.loss=10; y.weight=.3; x.gradient={.02342517f,.12f};y.gradient={-.004990552f,-.12f};
    auto e=Explain(s,p,0);
    Check(e.matches&&e.predicted&&*e.predicted>p.before[0]&&e.moment&&*e.moment<0,"Adam direction");
    Check(e.sum&&std::abs(*e.sum-p.gradient[0])<1.e-7,"weight applied twice");
    Check(Explain(s,p,1).cancellation==1,"cancellation");
    Check(Cosine(x,x,2)==1&&Cosine(x,y,2).value_or(0)<0&&!Cosine(x,y,4),"agreement");
    y.gradient.pop_back();
    Check(!Cosine(y,y,2)&&!Explain(s,p,1).sum,"incomplete evidence");
    a.call=2; Check(!Heads(s,p),"wrong invocation");
    s.branches.clear();
    p.after[1]+=.00025f;
    Check(Compare(s,p).mismatch==1,"first drift");
    p.second.clear();Check(!Explain(s,p,0).residual,"missing previous moments");
    p.frozen=true;Check(Compare(s,p).checked==0,"frozen");
    p.frozen=false;s.optimizer="SGD"; s.lr=.1;s.momentum=.9;
    p.first[1]=.2f; p.after[1]=.482f;
    Check(Explain(s,p,1).matches,"velocity");
    s.momentum=0;s.l1=.025;s.l2=.075;p.applied[1]=.1f;p.after[1]=.49f;
    e=Explain(s,p,1);Check(e.matches&&std::abs(e.penalty-.1)<1.e-7,"penalty");
    s.last_batch=2; s.mean=true; p.batches={{1,3,{1.f/6.f}},{2,2,{0}}};
    e=Explain(s,p,0);Check(e.sum&&std::abs(*e.sum-.1)<1.e-7,"uneven batches");
    p.batches.pop_back();Check(!Explain(s,p,0).sum,"missing batch");
    std::cout<<"Update presentation checks passed\n";
}
