#include "../oracle/oracle_test.h"
#include "../benchmarks/cyxloop_benchmark.h"
#include <cyxwiz/layers/attention.h>
#include <cyxwiz/attention_dimensions.h>
#include <cyxwiz/debug_hooks.h>
#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/sequential.h>
#include <cyxwiz/device.h>
#include "algorithms/arrayfire_backend_utils.h"
#include <arrayfire.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
// Seed the way training does: SeedCurrentArrayFireRandomEngine also resets the
// fused-attention dropout stream counter, which a bare af::setSeed leaves running
// (on GPUs with a fused attention provider the replay then draws other masks).
void Reseed(unsigned long long seed) { cyxwiz::SeedCurrentArrayFireRandomEngine(seed); }
void Check(bool ok,const std::string& message) {if(!ok) throw std::runtime_error(message);}
int rejected=0;
void Reject(const std::function<void()>& construct,const std::string& label) {
    Reseed(67);
    bool invalid=false;
    try {construct();}
    catch(const std::invalid_argument& e) {invalid=std::string(e.what()).size()>0;}
    Check(invalid,label+" must throw invalid_argument");
    const af::array after=af::randu(16);after.eval();
    Reseed(67);const af::array untouched=af::randu(16);untouched.eval();
    Check(af::allTrue<bool>(after==untouched),label+" must reject before weight RNG");
    ++rejected;
}
template<class Module>
void InvalidModule(const std::string& name) {
    const size_t large=static_cast<size_t>((std::numeric_limits<int>::max)())+1;
    for(size_t bad:{size_t{0},large,(std::numeric_limits<size_t>::max)()}) {
        Reject([&]{Module m(bad,2,8,0.0f,false);},name+" width");
        Reject([&]{Module m(4,bad,8,0.0f,false);},name+" heads");
        Reject([&]{Module m(4,2,bad,0.0f,false);},name+" FFN width");
    }
    Reject([]{Module m(4,3,8,0.0f,false);},name+" divisibility");
    for(float p:{-0.1f,1.0f,2.0f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        Reject([&]{Module m(4,2,8,p,false);},name+" dropout");
        Reject([&]{Module m(4,2,8,0.0f,false,p);},name+" FFN dropout");
    }
}
template<class Layer>
void InvalidLayer(const std::string& name) {
    for(int bad:{0,-1,(std::numeric_limits<int>::min)()}) {
        Reject([&]{Layer m(bad,2,8,0.0f,false);},name+" width");
        Reject([&]{Layer m(4,bad,8,0.0f,false);},name+" heads");
        Reject([&]{Layer m(4,2,bad,0.0f,false);},name+" FFN width");
    }
    Reject([]{Layer m(4,3,8,0.0f,false);},name+" divisibility");
    for(float p:{-0.1f,1.0f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        Reject([&]{Layer m(4,2,8,p,false);},name+" dropout");
        Reject([&]{Layer m(4,2,8,0.0f,false,p);},name+" FFN dropout");
    }
}
cyxwiz::Tensor Sample() {
    cyxwiz::Tensor x(std::vector<size_t>{1,3,4});
    for(size_t i=0;i<x.NumElements();++i)x.MutableData<float>()[i]=std::sin(static_cast<float>(i));
    x.GetSemanticArray().eval();return x;
}
std::string label;  // the case being compared, named in failures
void Equal(const cyxwiz::Tensor& actual,const cyxwiz::Tensor& expected,const char* what) {
    Check(actual.Shape()==expected.Shape(),label+" "+what+": valid configuration shape");
    const auto* a=actual.ReadData<float>();const auto* b=expected.ReadData<float>();
    float worst=0.0f;size_t at=0;
    for(size_t i=0;i<actual.NumElements();++i) {
        Check(std::isfinite(a[i]) && std::isfinite(b[i]),label+" "+what+": non-finite value");
        if(std::abs(a[i]-b[i])>worst){worst=std::abs(a[i]-b[i]);at=i;}
    }
    Check(worst<1e-6f,label+" "+what+": valid configuration numerical parity (max |diff| "+std::to_string(worst)+
          " at "+std::to_string(at)+": "+std::to_string(a[at])+" vs "+std::to_string(b[at])+")");
}
template<class Module,class Layer>
void ValidBlocks() {
    for(bool pre:{false,true}) for(float p:{0.0f,0.25f}) {
        Module module(4,2,7,p,pre,p);Layer layer(4,2,7,p,pre,p);
        module.SetParameters(layer.GetParameters());module.SetTraining(true);layer.SetTraining(true);
        label=module.GetName()+(pre?" pre-norm":" post-norm")+" p="+std::to_string(p);
        auto x=Sample();
        Reseed(52);const auto reference=layer.Forward(x);
        Reseed(52);Equal(module.Forward(x),reference,"forward");
        Equal(module.Backward(x),layer.Backward(x),"backward");
        Check(module.GetName().find("heads=2")!=std::string::npos,"valid requested head count");
    }
}
void CheckAttentionReplacement() {
    using namespace cyxwiz;
    constexpr size_t width = 8, heads = 4;
    float samples[3 * width];
    for (size_t i = 0; i < 3 * width; ++i) samples[i] = std::sin(0.39f * static_cast<float>(i));
    const Tensor input({1, 3, width}, samples), prefix({1, 2, width}, samples);
    const Tensor token({1, 1, width}, samples + 2 * width);
    for (int kv : {0, 2, 1}) {
        MultiHeadAttentionOptions options;
        options.causal = true;
        options.qk_norm = true;
        options.num_kv_heads = kv;
        MultiHeadAttentionModule attention(width, heads, 0.f, true, options);
        attention.SetTraining(false);
        const auto original = attention.GetParameters();
        const size_t kv_width = kv == 0 ? width : static_cast<size_t>(kv) * (width / heads);
        const std::vector<size_t> projection{kv_width, width};
        Check(original.at("W_k").Shape() == projection && original.at("W_v").Shape() == projection,
              "incorrect attention K/V dimensions");
        const auto reference = attention.Forward(input);
        attention.ForwardIncremental(prefix, 0);
        const auto invalid = [&](const char* name, const Tensor& bad) {
            try {
                attention.SetParameters({{"W_q", Tensor::Zeros({width, width})}, {name, bad}});
            } catch (const std::invalid_argument& e) {
                Check(std::string(e.what()).find(name) != std::string::npos, "missing invalid weight name");
                return;
            }
            Check(false, std::string("attention accepted malformed ") + name);
        };
        invalid("W_k", Tensor::Zeros({kv_width + 1, width}));
        invalid("W_v", Tensor{});
        invalid("b_k", Tensor({kv_width}, DataType::Int32));
        invalid("k_norm_gamma", Tensor::Zeros({width}));
        attention.SetParameters({{"grad_W_q", Tensor{}}});  // ignored, no effective weight change
        Equal(attention.GetParameters().at("W_q"), original.at("W_q"), "partial update after rejection");
        const auto last = attention.ForwardIncremental(token, 2);
        for (size_t i = 0; i < width; ++i)
            Check(std::abs(last.ReadData<float>()[i] - reference.ReadData<float>()[2 * width + i]) < 3e-5f,
                  "rejected attention update changed the cached prefix");

        attention.SetParameters({{"W_v", Tensor::Zeros(projection)}});
        bool stale_state_rejected = false;
        try { attention.ForwardIncremental(token, 3); } catch (const std::runtime_error&) { stale_state_rejected = true; }
        Check(stale_state_rejected, "standalone attention reused KV rows projected with old weights");
        Equal(attention.ForwardIncremental(input, 0), Tensor::Zeros(input.Shape()), "updated V projection");
        attention.Forward(input);
        attention.SetParameters({{"W_v", original.at("W_v")}});
        stale_state_rejected = false;
        try { attention.Backward(input); } catch (const std::exception&) { stale_state_rejected = true; }
        Check(stale_state_rejected, "standalone attention reused activations after a weight change");
        Equal(attention.Forward(input), reference, "restored V projection");
        Check(attention.Backward(input).Shape() == input.Shape(), "attention backward after fresh forward");
    }
    std::cout << "ok standalone MHA/GQA/MQA partial updates, invalid weights, KV and backward invalidation\n";
}

void CheckLoopWindowPrefill() {
    using namespace cyxwiz;
    struct RestoreProviders {
        bool previous = NeuralProvidersDisabledForTesting();
        ~RestoreProviders() { SetNeuralProvidersDisabledForTesting(previous); }
    } restore;
    SetNeuralProvidersDisabledForTesting(true);
    TransformerBlockOptions options;
    options.repeat = 2;
    options.step_signal = TransformerStepSignal::InputInjection;
    options.position_encoding = TransformerPositionEncoding::Rope;
    options.num_kv_heads = 1;
    options.sliding_window = 17;
    TransformerDecoderModule block(4, 2, 7, 0, true, 0, options);
    block.SetTraining(false);
    constexpr size_t batch = 2, width = 4, steps = 263;
    std::vector<float> samples(batch * steps * width);
    for (size_t i = 0; i < samples.size(); ++i) samples[i] = std::sin(0.13f * static_cast<float>(i));
    const auto reference = block.Forward(Tensor({batch, steps, width}, samples.data()));
    const auto* expected = reference.ReadData<float>();
    const auto part = [&](size_t offset, size_t count) {
        std::vector<float> tokens(batch * count * width);
        for (size_t b = 0; b < batch; ++b)
            std::copy_n(samples.data() + (b * steps + offset) * width, count * width,
                        tokens.data() + b * count * width);
        const Tensor input({batch, count, width}, tokens.data());
        const auto result = block.ForwardIncremental(input, offset);
        Check(result.Shape() == input.Shape(), "CyxLoop prefill changed the shape");
        const auto* actual = result.ReadData<float>();
        for (size_t b = 0; b < batch; ++b)
            for (size_t i = 0; i < count * width; ++i)
                Check(std::abs(actual[b * count * width + i] - expected[(b * steps + offset) * width + i]) < 5e-5f,
                      "CyxLoop window prefill disagrees with full causal attention");
    };
    part(0, 5);
    {
        int calls = 0;
        Check(!BackendDebugHooks::HasDebugEventCallback(), "unexpected active profiler in CyxLoop test");
        struct StopProfile {
            ~StopProfile() { BackendDebugHooks::SetDebugEventCallback({}); }
        } stop;
        BackendDebugHooks::SetDebugEventCallback([&](const std::string& source, const std::string& message) {
            if (source == "ModelSpan" && message.rfind("name=Decoder.attention ", 0) == 0) ++calls;
        });
        part(5, 257);  // nonzero absolute offset, full tile and a one-token tail
        Check(calls == 4, "CyxLoop fallback must bound prefill in both passes");
    }
    part(262, 1);  // every pass must retain its own KV history across the tail
    std::cout << "ok CyxLoop windowed ArrayFire prefill, batch 2, 2 chunks x 2 passes, continuation\n";
}

void CheckLoopAttention() {
    using namespace cyxwiz;
    CheckLoopWindowPrefill();
    TransformerBlockOptions options;
    options.repeat = 3;
    options.step_signal = TransformerStepSignal::StepEmbedding;
    options.num_kv_heads = 1;
    options.sliding_window = 2;
    TransformerDecoderModule block(4, 2, 7, 0, true, 0, options);
    block.SetTraining(false);
    const auto input = Sample();
    const auto full = block.Forward(input);
    const auto* expected = full.ReadData<float>();
    const auto check_rejected = [](auto operation, const char* message) {
        try { operation(); } catch (const std::exception&) { return; }
        Check(false, message);
    };
    const auto bad = Tensor::Ones({1, 3, 2});
    check_rejected([&] { block.Forward(bad); }, "Cyx loop accepted bad width");
    check_rejected([&] { block.Backward(input); }, "Cyx loop reused a failed forward");
    Equal(block.Forward(input), full, "Cyx loop recovers after failure");
    Check(block.Backward(input).Shape() == input.Shape(), "Cyx loop backward recovery");
    for (int run = 0; run < 2; ++run) {
        block.ResetIncrementalState();
        for (size_t t = 0; t < 3; ++t) {
            const Tensor token({1, 1, 4}, input.ReadData<float>() + 4 * t);
            const auto step = block.ForwardIncremental(token, t);
            const auto* values = step.ReadData<float>();
            for (size_t i = 0; i < 4; ++i)
                Check(std::abs(values[i] - expected[t * 4 + i]) < 3e-5f,
                      "looped decoder attention disagrees with full sequence");
        }
    }
    check_rejected([&] { block.Backward(input); }, "incremental decoding allowed backward");
    std::cout << "ok Cyx loop x3, step embedding, MQA, sliding window, KV reset, cache lifetime\n";

    // Cross both prefill and window boundaries. Absolute RoPE positions
    // keep advancing while causal and ALiBi distances use the retained rows.
    for (auto encoding : {TransformerPositionEncoding::Rope, TransformerPositionEncoding::Alibi}) {
        options.position_encoding = encoding;
        options.step_signal = TransformerStepSignal::InputInjection;
        options.sliding_window = encoding == TransformerPositionEncoding::Rope ? 3 : 2;
        TransformerDecoderModule chunked(4, 2, 7, 0, true, 0, options);
        chunked.SetTraining(false);
        float samples[32];
        for (size_t i = 0; i < 32; ++i) samples[i] = std::sin(0.47f * static_cast<float>(i));
        const auto sequence = chunked.Forward(Tensor({1, 8, 4}, samples));
        size_t offset = 0;
        for (size_t count : {4, 1, 3}) {
            const auto step = chunked.ForwardIncremental(Tensor({1, count, 4}, samples + offset * 4), offset);
            for (size_t i = 0; i < count * 4; ++i)
                Check(std::abs(step.ReadData<float>()[i] - sequence.ReadData<float>()[offset * 4 + i]) < 3e-5f,
                      "Cyx loop chunked decoding changed after window eviction");
            offset += count;
        }
    }
    MultiHeadAttentionLayer attention(4, 2);
    attention.SetTraining(false);
    attention.BeginIncremental(0, 2);
    attention.Forward(input);
    attention.EndIncremental();
    Check(attention.CachedPositions() == 3, "absolute position after KV eviction");
    attention.BeginIncremental(3, 0);
    check_rejected([&] { attention.SetParameters({{"W_v", Tensor::Zeros({4, 4})}}); },
                   "replaced weights within an active continuation");
    check_rejected([&] { attention.Forward(input); }, "widening the window reused incomplete history");
    attention.EndIncremental();
    attention.ResetKvCache();
    attention.BeginIncremental(0, 0);
    attention.Forward(input);
    attention.EndIncremental();
    Check(attention.CachedPositions() == 3, "unbounded attention after KV reset");
    std::cout << "ok Cyx loop chunked RoPE/ALiBi + input injection, KV eviction and reset\n";
    // An invalid update must leave the entire tied block untouched. A
    // successful one must invalidate any cache projected with older weights.
    const auto original = block.GetParameters();
    const auto& q = original.at("self_attn.W_q");
    const auto changed = Tensor::Zeros(q.Shape());
    check_rejected([&] { block.SetParameters({{"self_attn.W_q", changed},
                                              {"step_embedding", Tensor::Zeros({2, 4})}}); },
                   "accepted malformed loop embedding");
    Equal(block.GetParameters().at("self_attn.W_q"), q, "invalid embedding partially changed weights");
    check_rejected([&] { block.SetParameters({{"self_attn.W_k", Tensor::Zeros({4, 4})}}); },
                   "accepted incorrect MQA key projection");
    check_rejected([&] { block.SetParameters({{"norm1.gamma", Tensor({4}, DataType::Int32)}}); },
                   "accepted integer norm scale");
    block.ForwardIncremental(input, 0);
    block.SetParameters({{"self_attn.W_q", changed}});
    check_rejected([&] { block.ForwardIncremental(input, 3); }, "reused stale KV after weight change");
    block.SetParameters(original);
    Equal(block.Forward(input), full, "restored tied weights");
    std::cout << "ok CyxLoop parameter validation, restore and KV invalidation\n";
}

class ReluProbe : public cyxwiz::ReLUModule {
public:
    bool HasInput() const { return !input_cache_.Shape().empty(); }
};

void CheckForwardLifetime() {
    using namespace cyxwiz;
    int failures = 0;
    const auto verify = [&](bool ok, const char* what) {
        std::cout << (ok ? "ok " : "FAIL ") << what << '\n';
        if (!ok) ++failures;
    };
    const auto rejects = [](auto operation) {
        try { operation(); } catch (const std::exception&) { return true; }
        return false;
    };
    constexpr auto max = (std::numeric_limits<size_t>::max)();
    verify(rejects([&] { attention_dimensions::Elements({max / 4, 2}, "scores"); }) &&
               rejects([&] { attention_dimensions::Elements({65536, 65536, 65536, 65536}, "scores"); }),
           "reject Float32 byte and element overflow without allocation");
    ReluProbe relu;
    relu.SetTraining(false);
    const float values[] = {-2, 3, 0, 5};
    Tensor input({2, 2}, values);
    relu.Forward(input);
    input.MutableData<float>()[0] = 42;
    const auto grad = Tensor::Ones({2, 2});
    const auto dx = relu.Backward(grad);
    const auto* data = dx.ReadData<float>();
    verify(data[0] == 0 && data[1] == 1 && data[2] == 0 && data[3] == 1,
           "saved activation survives caller mutation");
    Equal(relu.Backward(grad), dx, "repeated evaluation backward");
    verify(rejects([&] { relu.Forward(Tensor({2, 2}, DataType::Int32)); }) && !relu.HasInput(),
           "failed ReLU leaves no cached activation");

    auto x = Sample();
    const Tensor bad = Tensor::Ones({1, 3, 2});
    TransformerEncoderModule encoder(4, 2, 7, 0, true);
    encoder.Forward(x);
    verify(rejects([&] { encoder.Forward(bad); }) && rejects([&] { encoder.Backward(x); }),
           "encoder cannot reuse a previous batch after failure");
    const auto encoder_params = encoder.GetParameters();
    verify(rejects([&] { encoder.SetParameters({{"self_attn.W_q", Tensor::Zeros({4, 4})},
                                                 {"linear2.weights", Tensor::Zeros({7, 4})}}); }),
           "encoder rejects malformed FFN update");
    Equal(encoder.GetParameters().at("self_attn.W_q"), encoder_params.at("self_attn.W_q"),
          "rejected encoder update is atomic");
    MultiHeadAttentionLayer scalar(1, 1);
    const auto scalar_input = Tensor::Ones({1, 3, 1});
    verify(scalar.Forward(scalar_input).Shape() == scalar_input.Shape() &&
               scalar.Backward(scalar_input).Shape() == scalar_input.Shape(),
           "attention retains width-one projection matrices");
    TransformerDecoderLayer decoder(4, 2, 7, 0, true);
    verify(rejects([&] { decoder.SetParameters({{"self_attn.W_q", Tensor::Zeros({3, 4})}}); }),
           "decoder refuses malformed query projection");
    const auto memory = Sample();
    decoder.Forward(x, memory, nullptr, nullptr);
    decoder.Backward(x);
    verify(decoder.GetLastMemoryGradient().Shape() == x.Shape() &&
               rejects([&] { decoder.Forward(x, bad, nullptr, nullptr); }) &&
               rejects([&] { decoder.Backward(x); }) && rejects([&] { decoder.GetLastMemoryGradient(); }),
           "invalid encoder memory invalidates decoder backward and memory gradient");
    MultiHeadAttentionLayer three_heads(6, 3);
    verify(three_heads.AlibiSlopes() == std::vector<float>{0.0625f, 0.00390625f, 0.25f},
           "three-head ALiBi schedule");
    MultiHeadAttentionLayer attention(4, 2);
    attention.Forward(x);
    verify(rejects([&] { attention.Forward(bad); }) &&
               attention.GetAttentionWeights().Shape().empty() && rejects([&] { attention.Backward(x); }),
           "attention cannot reuse a previous batch after failure");
    attention.Forward(x);
    verify(attention.Backward(x).Shape() == x.Shape(), "attention recovers after failure");
    LinearAttentionModule linear(4, 2);
    linear.Forward(x);
    verify(rejects([&] { linear.Forward(bad); }) && rejects([&] { linear.Backward(x); }),
           "linear attention cannot reuse a previous batch after failure");
    MultiHeadAttentionOptions options;
    options.num_kv_heads = -1;
    verify(rejects([&] { MultiHeadAttentionModule invalid(4, 2, 0, true, options); }),
           "negative KV heads cannot silently become full attention");
    Check(failures == 0, "activation and attention contracts");
}
} // namespace
int main(int argc,char**argv) {
    try {
        cyxwiz::test::PrintOracleHeader("test_transformer_constructor");
        const bool benchmark = argc == 4 && std::string(argv[2]) == "--benchmark";
        Check(argc <= 2 || benchmark, "Usage: test_transformer_constructor [cpu|cuda|opencl [--benchmark encoder|1|2|4|8]]");
        std::optional<cyxwiz::test::RequestedTestDevice> requested;
        Check(cyxwiz::test::ReadRequestedTestDevice(requested),"CYXWIZ_TEST_ARRAYFIRE_BACKEND");
        const std::string backend=argc>=2?std::string(argv[1]):requested?requested->name:std::string("cpu");
        // Benchmark mode also names the backend on the command line. Honor
        // the same per-backend device index as the computation oracles.
        const int device_id = requested && requested->name == backend ? requested->id : 0;
        Check(backend=="cpu"||backend=="cuda"||backend=="opencl","backend name");
        auto activation=cyxwiz::Device(backend=="cpu"?cyxwiz::DeviceType::CPU:
            backend=="cuda"?cyxwiz::DeviceType::CUDA:cyxwiz::DeviceType::OPENCL,device_id).ActivateExact(true);
        Check(activation.success && activation.execution_validated,activation.message);
        std::printf("device: %s %d\n",backend.c_str(),activation.effective_device_id);
        if (benchmark) {
            const std::string count = argv[3];
            Check(count == "encoder" || count == "1" || count == "2" || count == "4" || count == "8",
                  "invalid benchmark repeat");
            Reseed(54);
            cyxwiz::test::BenchmarkCyxLoop(count == "encoder" ? 0 : std::stoi(count));
            return 0;
        }
        CheckForwardLifetime();
        CheckAttentionReplacement();
        CheckLoopAttention();
        Reject([] {
            cyxwiz::TransformerBlockOptions o;
            o.repeat = 3;
            o.num_kv_heads = -1;
            cyxwiz::TransformerDecoderModule invalid(4, 2, 7, 0, true, 0, o);
        }, "looped decoder negative KV heads");
        InvalidModule<cyxwiz::TransformerEncoderModule>("encoder module");
        InvalidModule<cyxwiz::TransformerDecoderModule>("decoder module");
        InvalidLayer<cyxwiz::TransformerEncoderLayer>("encoder layer");
        InvalidLayer<cyxwiz::TransformerDecoderLayer>("decoder layer");
        const size_t large=static_cast<size_t>((std::numeric_limits<int>::max)())+1;
        for(size_t bad:{size_t{0},large,(std::numeric_limits<size_t>::max)()}) {
            Reject([&]{cyxwiz::MultiHeadAttentionModule m(bad,2);},"attention width");
            Reject([&]{cyxwiz::MultiHeadAttentionModule m(4,bad);},"attention heads");
        }
        Reject([]{cyxwiz::MultiHeadAttentionModule m(4,3);},"attention divisibility");
        for(float p:{-0.1f,1.0f,2.0f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()})
            Reject([&]{cyxwiz::MultiHeadAttentionModule m(4,2,p);},"attention dropout");
        ValidBlocks<cyxwiz::TransformerEncoderModule,cyxwiz::TransformerEncoderLayer>();
        ValidBlocks<cyxwiz::TransformerDecoderModule,cyxwiz::TransformerDecoderLayer>();
        for(float p:{0.0f,0.25f}) {
            cyxwiz::MultiHeadAttentionModule module(4,2,p);cyxwiz::MultiHeadAttentionLayer layer(4,2,p);
            // The module declares its standard (non-causal) mask, which lets a fused
            // attention provider serve it; declare the same on the layer so both take
            // one path (the fused kernel draws its own dropout masks).
            layer.DeclareStandardMask(false,0);
            module.SetParameters(layer.GetParameters());module.SetTraining(true);layer.SetTraining(true);
            label=module.GetName()+" p="+std::to_string(p);
            auto x=Sample();Reseed(52);const auto reference=layer.Forward(x);
            Reseed(52);Equal(module.Forward(x),reference,"forward");Equal(module.Backward(x),layer.Backward(x),"backward");
        }
        std::cout<<"PASS "<<backend<<": "<<rejected<<" invalid constructors rejected before RNG; 10 valid module/layer forward/backward cases\n";
    }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
}
