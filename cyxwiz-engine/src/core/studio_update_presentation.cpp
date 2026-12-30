#include "studio_update_presentation.h"
#include "studio_optimizer_presentation.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>

namespace cyxwiz::studio_update {
size_t Elements(const Parameter& p) {
    size_t n = 1;
    for (const size_t d : p.shape) {
        if (!d || n > std::numeric_limits<size_t>::max()/d) return 0;
        n *= d;
    }
    return n;
}

bool Matches(const Step& s, const Parameter& p, const std::string& run, int epoch,
             const std::vector<int>& nodes) {
    const auto key = studio_optimizer::ParseParameter(p.name);
    return !run.empty() && s.run == run && s.epoch == epoch && s.batch >= 1 &&
           s.last_batch >= s.batch && s.before_step >= 0 && s.after_step > 0 &&
           s.after_step - 1 == s.before_step && p.module >= 0 && p.node >= 0 &&
           key && key->module == size_t(p.module) && key->module < nodes.size() &&
           nodes[key->module] == p.node && Elements(p) >= p.before.size() && !p.before.empty();
}

const Attribution* Heads(const Step& s, const Parameter& p) {
    const auto it = s.branches.find(p.name);
    if (it == s.branches.end() || s.batch != s.last_batch || p.frozen) return nullptr;
    const auto& a = it->second;
    if (a.node != p.node || a.module != p.module || a.call != p.call || p.call < 1 ||
        a.shape != p.shape || a.heads.size()<2 || a.heads.size()>kHeads) return nullptr;
    std::set<int> seen;
    for (const auto& h : a.heads)
        if (h.loss<0 || !seen.insert(h.loss).second || !(h.weight>0) || !std::isfinite(h.weight) ||
            h.gradient.size()>Elements(p)) return nullptr;
    return &a;
}

Value Cosine(const Branch& a, const Branch& b, size_t n) {
    if (!n || a.gradient.size()!=n || b.gradient.size()!=n) return {};
    double aa=0, bb=0, ab=0;
    for (size_t i=0; i<n; ++i) {
        const double x=a.gradient[i], y=b.gradient[i];
        aa+=x*x; bb+=y*y; ab+=x*y;
    }
    if (!(aa>0 && bb>0) || !std::isfinite(aa+bb+ab)) return {};
    return std::clamp(ab/std::sqrt(aa*bb), -1., 1.);
}

static void Contributions(const Step& s, const Parameter& p, size_t i, Explanation& e) {
    if (const auto* a = Heads(s,p)) {
        double sum = 0, magnitude = 0;
        for (const auto& h : a->heads) {
            if (i>=h.gradient.size() || !std::isfinite(h.gradient[i])) {
                e.coverage = "Incomplete branch values. The coordinate sum is unknown.";
                return;
            }
            e.terms.push_back({h.label, "Loss #" + std::to_string(h.loss), h.gradient[i]});
            sum += h.gradient[i];
            magnitude += std::abs(double(h.gradient[i]));
        }
        e.sum = sum;
        if (magnitude>0) e.cancellation = 1-std::abs(sum)/magnitude;
    } else if (s.last_batch > s.batch && !p.batches.empty()) {
        const double denominator = s.mean ? std::accumulate(p.batches.begin(),p.batches.end(),0.,
            [](double x,const auto& b){return x+b.weight;}) : 1.;
        if (size_t(s.last_batch-s.batch+1)!=p.batches.size() || !(denominator>0)) {
            e.coverage="The complete accumulation window was not retained.";
            return;
        }
        double total=0;
        for (const auto& batch : p.batches) {
            if (batch.batch!=s.batch+int(e.terms.size()) || i>=batch.gradient.size()) {
                e.coverage="Missing batch gradient. No window sum is available.";
                return;
            }
            const double value=batch.gradient[i]*(s.mean ? batch.weight/denominator : 1.);
            e.terms.push_back({"Batch "+std::to_string(batch.batch),s.mean?"Weighted mean":"Sum",value});
            total+=value;
        }
        e.sum=total;
    } else if (i < p.gradient.size()) {
        e.terms.push_back({"Data gradient","Before regularization",p.gradient[i]});
        e.coverage = s.branch_note;
    }
}

Explanation Explain(const Step& s, const Parameter& p, size_t i) {
    Explanation e;
    if (p.frozen) {
        e.reason="Frozen parameter. The optimizer skipped this weight and its state.";
        return e;
    }
    if (i>=p.before.size() || i>=Elements(p)) {
        e.reason="This coordinate was outside the capture.";
        return e;
    }
    Contributions(s,p,i,e);
    const double w=p.before[i];
    e.penalty=s.l1*((w>0)-(w<0))+2*s.l2*w;
    if (!e.sum && i<p.gradient.size() && !Heads(s,p) && s.last_batch==s.batch) {
        if (s.l1>0) e.terms.push_back({"L1 penalty","Sign of parameter",s.l1*((w>0)-(w<0))});
        if (s.l2>0) e.terms.push_back({"L2 penalty","Twice the coefficient times the weight",2*s.l2*w});
        if (s.clip>0 && i<p.applied.size())
            e.terms.push_back({"Clipping","Change in gradient",p.applied[i]-p.gradient[i]-e.penalty});
    }
    if (i>=p.applied.size() || i>=p.after.size() || !std::isfinite(w) || !std::isfinite(p.applied[i])) {
        e.reason="The applied gradient or endpoint is unavailable for this coordinate.";
        return e;
    }
    const double g=p.applied[i], decay=p.no_decay?0.:s.weight_decay;
    double next=0;
    if (s.optimizer=="Adam" || s.optimizer=="AdamW") {
        if (p.step<1 || i>=p.first.size() || i>=p.second.size() || s.beta1<0 || s.beta2<0 ||
            s.beta1>=1 || s.beta2>=1 || !(s.epsilon>0)) {
            e.reason="Adam needs both previous moments and a verified parameter step.";
            return e;
        }
        e.moment=s.beta1*p.first[i]+(1-s.beta1)*g;
        e.variance=s.beta2*p.second[i]+(1-s.beta2)*g*g;
        e.corrected=*e.moment/(1-std::pow(s.beta1,p.step));
        e.corrected_variance=*e.variance/(1-std::pow(s.beta2,p.step));
        next=w*(1-s.lr*decay)-s.lr* *e.corrected/(std::sqrt(*e.corrected_variance)+s.epsilon);
    } else if (s.optimizer=="SGD") {
        double direction=g+decay*w;
        if (s.momentum>0) {
            if (i>=p.first.size()) {
                e.reason="The preceding velocity is missing.";
                return e;
            }
            e.moment=s.momentum*p.first[i]+direction;
            direction=s.nesterov?direction+s.momentum* *e.moment:*e.moment;
        }
        next=w-s.lr*direction;
    } else {
        e.reason="Only SGD, Adam and AdamW have an endpoint calculation.";
        return e;
    }
    if (!std::isfinite(next) || !std::isfinite(p.after[i])) {
        e.reason="A non-finite value prevents numerical comparison.";
        return e;
    }
    e.predicted=next;
    e.residual=p.after[i]-next;
    e.tolerance=1.e-6+1.e-5*std::abs(double(p.after[i]));
    e.matches=std::abs(*e.residual)<=*e.tolerance;
    return e;
}

Scan Compare(const Step& s,const Parameter& p) {
    Scan result;
    for (size_t i=0;i<p.before.size();++i) {
        const auto e=Explain(s,p,i);
        if (!e.residual) continue;
        ++result.checked;
        if (!e.matches && !result.mismatch) result.mismatch=i;
    }
    return result;
}
} // namespace cyxwiz::studio_update
