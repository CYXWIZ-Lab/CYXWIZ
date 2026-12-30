#include "../src/core/formats/cyxmodel_archive.h"
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/formats/half_precision.h"
#include "../src/core/formats/package_needs.h"
#include "../src/core/graph_model.h"
#include "../src/core/node_metadata.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/model_converter.h"
#include <cyxwiz/utilities.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;
using namespace cyxwiz;
using namespace cyxwiz::formats;
void Check(bool ok,const std::string& message) { if(!ok) throw std::runtime_error(message); }
template<class F> void Reject(F action,const std::string& message) {
    bool rejected=false;
    try { action(); } catch(const std::exception&) { rejected=true; }
    Check(rejected,message);
}
std::vector<uint8_t> Bytes(const fs::path& path) {
    std::ifstream input(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(input),std::istreambuf_iterator<char>()};
}
void Put(const fs::path& path,const std::vector<uint8_t>& bytes) {
    std::ofstream output(path,std::ios::binary);
    output.write(reinterpret_cast<const char*>(bytes.data()),bytes.size());
    Check(static_cast<bool>(output),"fixture write failed");
}
void ConvertRoundtrip(const fs::path& source,const fs::path& root) {
    const auto binary=root/"converted.cyxmodel";
    Check(ModelConverter::DirectoryToBinary(source.string(),binary.string()),ModelConverter::GetLastError());
    Check(CyxModelArchive::IsV3(binary),"converter must write v3");
    const auto directory=root/"unpacked.cyxmodel";
    Check(ModelConverter::BinaryToDirectory(binary.string(),directory.string()),ModelConverter::GetLastError());
    const auto original=CyxModelArchive::Read(source);
    Check(original==CyxModelArchive::Read(binary),"directory->binary payload identity");
    Check(original==CyxModelArchive::Read(directory),"binary->directory payload identity");
    const auto again=root/"repacked.cyxmodel";
    Check(ModelConverter::DirectoryToBinary(directory.string(),again.string()),ModelConverter::GetLastError());
    Check(Bytes(binary)==Bytes(again),"deterministic v3 repacking");
    Check(!ModelConverter::BinaryToDirectory(binary.string(),directory.string()),"existing directory must be preserved");
    Check(original==CyxModelArchive::Read(directory),"failed conversion changed directory");
}
int main(int argc,char** argv) {
    try {
        if(argc==3) {
            const fs::path root(argv[2]);
            Check(!fs::exists(root),"actual conversion output already exists");
            fs::create_directories(root);
            ConvertRoundtrip(argv[1],root);
            std::cout<<"Actual package conversion roundtrip passed\n";
            return 0;
        }
        Check(argc==1,"usage: test [source_directory new_output_directory]");
        const auto root=fs::temp_directory_path()/("cyxmodel-v3-"+Utilities::GenerateUUIDs(1).front());
        fs::create_directory(root);
        const auto path=root/"model.cyxmodel";
        const CyxModelAssets assets={{"manifest.json",{'{','}'}},{"sub/bytes.bin",{0,1,0,255}}};
        CyxModelArchive::WriteBinary(path,assets);
        Check(fs::is_regular_file(path) && CyxModelArchive::IsV3(path),"binary header and layout");
        Check(CyxModelArchive::Read(path)==assets,"binary payload identity including NUL");
        const auto original=Bytes(path);
        for (const auto& name : {"../escape","/absolute","C:/drive","sub\\escape","a/./b","NUL.bin"})
            Reject([&]{CyxModelArchive::WriteBinary(path,{{name,{1}}});},"unsafe path accepted");
        Reject([&]{CyxModelArchive::WriteBinary(path,{{"A",{1}},{"a",{2}}});},"case collision accepted");
        Reject([&]{CyxModelArchive::WriteBinary(path,{{"a",{1}},{"a/b",{2}}});},"file/directory collision accepted");
        Check(Bytes(path)==original,"rejected export changed destination");
        const auto bad=root/"bad.cyxmodel";
        auto modified=original; modified.back()^=1; Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad);},"corrupt digest accepted");
        modified=original; modified.pop_back(); Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad);},"truncated payload accepted");
        modified=original; modified.push_back(0); Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad);},"trailing bytes accepted");
        modified=original; modified[4]=99; Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad);},"unknown version accepted");
        modified=original; modified[8]=1; Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad);},"unsupported compression accepted");
        CyxModelArchiveLimits tiny; tiny.payload_bytes=1;
        Reject([&]{CyxModelArchive::Read(path,tiny);},"payload budget ignored");
        tiny={}; tiny.entries=1;
        Reject([&]{CyxModelArchive::Read(path,tiny);},"entry budget ignored");
        // Only the entries asked for: the others keep their place but not their bytes
        const auto only=[](const std::string& name) {
            return [name](const std::string& entry) { return entry==name; };
        };
        Check(CyxModelArchive::Read(path,{},only("manifest.json"))==CyxModelAssets{{"manifest.json",{'{','}'}}},
              "a wanted entry alone");
        Check(CyxModelArchive::Read(path,{},only("absent")).empty(),"an entry the package lacks is not an error");
        modified=original; modified.back()^=1; Put(bad,modified);
        Check(CyxModelArchive::Read(bad,{},only("manifest.json")).size()==1,"another entry's damage does not matter");
        Reject([&]{CyxModelArchive::Read(bad,{},only("sub/bytes.bin"));},"a wanted entry's damage accepted");
        modified=original; modified.pop_back(); Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad,{},only("manifest.json"));},"cut package accepted by a partial read");
        modified=original; modified.push_back(0); Put(bad,modified);
        Reject([&]{CyxModelArchive::Read(bad,{},only("manifest.json"));},"trailing bytes accepted by a partial read");
        tiny={}; tiny.payload_bytes=3;
        Reject([&]{CyxModelArchive::Read(path,tiny,only("manifest.json"));},"payload budget ignored by a partial read");
        // One entry at a time, both ways: the same file, and no entry made before its turn
        std::vector<std::string> turns;
        CyxModelEntries entries;
        for (const auto& [name,data] : assets)
            entries[name]={data.size(),[&turns,&name=name,&data=data]{turns.push_back(name); return data;}};
        const auto streamed=root/"streamed.cyxmodel";
        CyxModelArchive::WriteEntries(streamed,entries);
        Check(Bytes(streamed)==original && turns==std::vector<std::string>{"manifest.json","sub/bytes.bin"},"entries written in turn");
        turns.clear();
        CyxModelAssets one_by_one;
        CyxModelArchive::ForEach(streamed,[&](const std::string& name,std::vector<uint8_t>&& data) {
            turns.push_back(name); one_by_one[name]=std::move(data);
        });
        Check(one_by_one==assets && turns.size()==2,"entries read in turn");
        entries["manifest.json"].size=3;
        Reject([&]{CyxModelArchive::WriteEntries(streamed,entries);},"an entry of another size than announced");
        Check(Bytes(streamed)==original,"a failed write in turn changed the file");
        modified=original; modified.back()^=1; Put(bad,modified);
        turns.clear();
        Reject([&]{CyxModelArchive::ForEach(bad,[&](const std::string& name,std::vector<uint8_t>&&) {turns.push_back(name);});},
               "damage accepted one entry at a time");
        Check(turns==std::vector<std::string>{"manifest.json"},"a damaged entry was handed over");
        Check(CyxModelArchiveLimits{}.payload_bytes>uint64_t{1}<<40,"a package has no size limit of its own");
        // Recreate the original v3 layout and contiguous digest input independently.
        auto raw_archive = [](const std::string& name, const std::string& data = "x") {
            std::vector<uint8_t> bytes;
            auto integer=[&](uint64_t value,size_t count) {
                for(size_t i=0;i<count;++i) bytes.push_back(static_cast<uint8_t>(value>>(8*i)));
            };
            integer(0x43595857,4); integer(3,4); integer(0,4); integer(1,4);
            integer(name.size(),4); integer(data.size(),8);
            const auto hash=Utilities::HashText(name+std::string(1,'\0')+data,"sha256");
            Check(hash.success && hash.sha256_hash.size()==64,"reference SHA-256 failed");
            bytes.insert(bytes.end(),hash.sha256_hash.begin(),hash.sha256_hash.end());
            bytes.insert(bytes.end(),name.begin(),name.end());
            bytes.insert(bytes.end(),data.begin(),data.end());
            return bytes;
        };
        const auto parity = root/"parity.cyxmodel";
        const std::string utf8_name = "sub/\xc3\xa9.bin";
        for (size_t length : {0, 1, 44, 45, 52, 53, 54, 65537}) {
            std::string data(length, '\0');
            for (size_t i = 0; i < length; ++i) data[i] = static_cast<char>(i % 256);
            const auto reference = raw_archive(utf8_name, data);
            const CyxModelAssets expected = {{utf8_name, std::vector<uint8_t>(data.begin(), data.end())}};
            Put(parity, reference);
            Check(CyxModelArchive::Read(parity) == expected,"read original v3 digest");
            CyxModelArchive::WriteBinary(parity, expected);
            Check(Bytes(parity) == reference,"v3 archive bytes changed");
        }
        Put(bad,raw_archive("../escape"));
        Reject([&]{CyxModelArchive::Read(bad);},"reader accepted traversal with valid digest");
        Put(bad,raw_archive(std::string(1,static_cast<char>(255))));
        Reject([&]{CyxModelArchive::Read(bad);},"reader accepted invalid UTF-8");
        Put(root/"blocker",{1});
        Reject([&]{CyxModelArchive::WriteBinary(root/"blocker"/"out",assets);},"invalid output parent accepted");
        Check(Bytes(path)==original,"failed writes changed existing output");
        fs::create_directory(root/"occupied");
        Reject([&]{CyxModelArchive::WriteBinary(root/"occupied",assets);},"binary replaced directory");

        // Complete native export preserves five supported tensor types.
        CyxModelFormat format;
        ModelManifest manifest; manifest.has_graph=true;
        TrainingConfig config;
        ExportOptions options;
        std::map<std::string,std::vector<uint8_t>> weights={
            {"float32",{1,2,3,4}},{"float64",{1,2,3,4,5,6,7,8}},
            {"int32",{4,3,2,1}},{"int64",{8,7,6,5,4,3,2,1}},{"uint8",{255}}};
        std::map<std::string,std::vector<int64_t>> shapes;
        for(const auto& pair:weights) shapes[pair.first]={1};
        const std::map<std::string,TensorDType> dtypes={{"float32",TensorDType::Float32},
            {"float64",TensorDType::Float64},{"int32",TensorDType::Int32},
            {"int64",TensorDType::Int64},{"uint8",TensorDType::UInt8}};
        const auto typed=root/"typed.cyxmodel";
        Check(format.Create(typed.string(),manifest,"{\"nodes\":[]}",config,nullptr,weights,shapes,nullptr,options,&dtypes),format.GetLastError());
        Check(fs::is_regular_file(typed),"default export is not a single file");
        std::map<std::string,std::vector<uint8_t>> loaded;
        std::map<std::string,std::vector<int64_t>> loaded_shapes;
        std::map<std::string,TensorDType> loaded_dtypes;
        std::string graph;
        Check(format.Extract(typed.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes),format.GetLastError());
        Check(weights==loaded && shapes==loaded_shapes && dtypes==loaded_dtypes,"mixed dtype roundtrip");
        const auto inventory = CyxModelArchive::Read(typed);
        const auto metadata = nlohmann::json::parse(inventory.at("weights/manifest.json"));
        size_t serialized_bytes = 0;
        for (const auto& [name, data] : weights) {
            // Each rank-one value has a rank, one dimension and a dtype.
            const auto size = inventory.at("weights/" + name + ".bin").size();
            Check(size == data.size() + 16, "rank-one serialized size mismatch");
            serialized_bytes += size;
        }
        Check(metadata.at("total_bytes") == serialized_bytes &&
              metadata.at("total_tensors") == weights.size(), "serialized weight totals");
        // What a package says about itself needs none of its weights; loading and a full check do
        auto hurt=Bytes(typed);
        const std::string last_name="weights/uint8.bin";
        const auto at=std::search(hurt.begin(),hurt.end(),last_name.begin(),last_name.end());
        Check(at!=hurt.end(),"fixture tensor not found");
        *(at+static_cast<std::ptrdiff_t>(last_name.size()+16))^=1; Put(bad,hurt);
        std::string probed_graph;
        const auto probe=format.Probe(bad.string(),&probed_graph);
        Check(probe.valid && probe.layer_shapes.size()==weights.size() && probed_graph==graph,"facts and graph without the weights");
        Check(!format.Probe(bad.string(),nullptr,true).valid,"a full check accepted a damaged weight");
        Check(!format.Extract(bad.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{}),"a damaged weight was loaded");
        // 16 bits: every value of both types, there and back, and against their definition
        for (const auto half : {TensorDType::BFloat16,TensorDType::Float16}) {
            for (uint32_t value=0;value<65536;++value) {
                const uint32_t bits=half_precision::Float32Of(static_cast<uint16_t>(value),half);
                const auto back=half==TensorDType::BFloat16 ? half_precision::BFloat16Of(bits) : half_precision::Float16Of(bits);
                Check(back && *back==value,"a 16-bit value changed: "+std::to_string(value));
                const int exponent=(value>>10)&31, fraction=value&1023;
                if (half==TensorDType::BFloat16 || exponent==31) continue;
                float number; std::memcpy(&number,&bits,4);
                const double defined=(value&32768 ? -1.0 : 1.0)*
                    (exponent ? std::ldexp(1024.0+fraction,exponent-25) : std::ldexp(static_cast<double>(fraction),-24));
                Check(number==defined,"a Float16 is not its definition: "+std::to_string(value));
            }
        }
        // A model whose weights all fit is stored in 16 bits and comes back in Float32, bit for bit
        const auto floats=[](std::vector<float> values) {
            std::vector<uint8_t> bytes(values.size()*4);
            std::memcpy(bytes.data(),values.data(),bytes.size());
            return bytes;
        };
        const std::map<std::string,std::vector<int64_t>> two_shapes={{"a",{2}},{"b",{2}}};
        const auto stored=[&](const std::vector<float>& a,const std::vector<float>& b) {
            const std::map<std::string,std::vector<uint8_t>> two={{"a",floats(a)},{"b",floats(b)}};
            const auto file=root/"half.cyxmodel";
            Check(format.Create(file.string(),manifest,graph,config,nullptr,two,two_shapes,nullptr,{}),format.GetLastError());
            Check(format.Extract(file.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes),format.GetLastError());
            Check(loaded==two && loaded_dtypes.at("a")==TensorDType::Float32 && loaded_dtypes.at("b")==TensorDType::Float32,
                  "a weight changed in its package");
            return nlohmann::json::parse(CyxModelArchive::Read(file).at("weights/manifest.json")).at("tensors").at(0).at("dtype").get<int>();
        };
        Check(stored({1.5f,-0.0f},{131072.0f,0.0f})==static_cast<int>(TensorDType::BFloat16),"values of BFloat16");
        Check(stored({1.0009765625f,-65504.0f},{0.0f,5.9604644775390625e-08f})==static_cast<int>(TensorDType::Float16),"values of Float16");
        Check(stored({0.1f,1.0f},{0.0f,0.0f})==static_cast<int>(TensorDType::Float32),
              "one weight that does not fit keeps the whole package in Float32");
        // The weights in turn, widened as Extract gives them
        {
            const auto file=root/"half.cyxmodel";
            stored({1.5f,-0.0f},{2.0f,0.0f});
            WeightsManifest contents;
            Check(format.ReadContents(file.string(),manifest,graph,config,contents),format.GetLastError());
            std::map<std::string,std::vector<uint8_t>> in_turn;
            const auto take=[&](const TensorMeta& weight,std::vector<uint8_t>&& data) {
                Check(weight.dtype==TensorDType::Float32 && weight.shape==std::vector<int64_t>{2},"a weight's type and shape");
                in_turn[weight.name]=std::move(data);
            };
            Check(contents.tensors.size()==2 && format.ReadWeights(file.string(),contents,take),format.GetLastError());
            Check(in_turn==std::map<std::string,std::vector<uint8_t>>{{"a",floats({1.5f,-0.0f})},{"b",floats({2.0f,0.0f})}},"weights read in turn");
            auto more=contents;
            more.tensors.push_back(more.tensors.front()); more.tensors.back().name="c";
            Check(!format.ReadWeights(file.string(),more,take) && format.GetLastError().find("Missing tensor payload: c")!=std::string::npos,
                  "a weight the package lacks");
            more=contents; more.tensors.front().shape={1,2};
            Check(!format.ReadWeights(file.string(),more,take) && format.GetLastError().find("mismatch: a")!=std::string::npos,
                  "a weight of another shape than the package says");
        }
        // What a package needs from the version that opens it: written from its graph and weights, checked before it is built
        {
            using Json=nlohmann::json;
            const int dense=static_cast<int>(gui::NodeType::Dense), norm=static_cast<int>(gui::NodeType::LayerNorm);
            const auto node=[](int type,const std::map<std::string,std::string>& settings) {
                Json made; made["type"]=type; made["name"]="n"; made["parameters"]=settings; return made;
            };
            const auto graph_of=[&](size_t copies) {
                Json nodes=Json::array();
                for(size_t i=0;i<copies;++i) {
                    nodes.push_back(node(dense,{{"units","8"},{"use_bias","false"}}));
                    nodes.push_back(node(norm,{{"norm_type","rms_norm"},{"elementwise_affine","true"},{"not_a_setting","1"}}));
                }
                Json made; made["nodes"]=nodes; return made.dump();
            };
            const auto needs_of=[&](const fs::path& file,const std::string& with_graph) {
                Check(format.Create(file.string(),manifest,with_graph,config,nullptr,weights,shapes,nullptr,{},&dtypes),format.GetLastError());
                return Json::parse(CyxModelArchive::Read(file).at("manifest.json")).at("needs");
            };
            const auto file=root/"needs.cyxmodel";
            const Json needs=needs_of(file,graph_of(1));
            const auto has=[&](const Json& wanted) {
                return std::any_of(needs.begin(),needs.end(),[&](Json entry) { entry.erase("name"); return entry==wanted; });
            };
            const auto name_of=[&](const Json& wanted) {
                for(Json entry:needs) { const std::string name=entry.value("name",""); entry.erase("name"); if(entry==wanted) return name; }
                return std::string();
            };
            Check(has({{"node",dense}}) && has({{"node",norm}}),"the package lists its nodes: "+needs.dump());
            Check(has({{"node",dense},{"setting","use_bias"}}) && has({{"node",dense},{"setting","units"}}),"and their settings that are not at their default");
            Check(has({{"node",norm},{"setting","norm_type"},{"value","rms_norm"}}),"and a choice with its value");
            Check(name_of({{"node",norm},{"setting","norm_type"},{"value","rms_norm"}}).find("Normalization = RMS norm")!=std::string::npos &&
                  name_of({{"node",dense},{"setting","use_bias"}}).find(": Bias")!=std::string::npos,
                  "each with the words a user knows: "+name_of({{"node",norm},{"setting","norm_type"},{"value","rms_norm"}}));
            Check(!has({{"node",norm},{"setting","elementwise_affine"}}) && !has({{"node",norm},{"setting","not_a_setting"}}),
                  "a setting at its default, and a key that is no setting, add nothing");
            for(const TensorDType type:{TensorDType::Float32,TensorDType::Float64,TensorDType::Int32,TensorDType::Int64,TensorDType::UInt8})
                Check(has({{"weights",static_cast<int>(type)}}),"and the types its weights are stored in");
            Check(needs_of(root/"needs30.cyxmodel",graph_of(30))==needs,"thirty equal blocks need what one needs");
            Check(formats::MissingPackageNeeds(needs).empty(),"this version has all of it");
            Check(format.Extract(file.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes),format.GetLastError());

            // A package that needs something this version does not have is refused, with its name
            const auto assets=CyxModelArchive::Read(file);
            const auto refused=[&](const Json& changed_needs,const std::string& word) {
                auto changed=assets;
                Json changed_manifest=Json::parse(assets.at("manifest.json"));
                changed_manifest["needs"]=changed_needs;
                const std::string text=changed_manifest.dump();
                changed["manifest.json"]=std::vector<uint8_t>(text.begin(),text.end());
                const auto other=root/"needs_more.cyxmodel";
                fs::remove(other);
                CyxModelArchive::WriteBinary(other,changed);
                const bool opened=format.Extract(other.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes);
                const std::string said=format.GetLastError();
                const auto probe=format.Probe(other.string());
                Check(!opened && said.find(word)!=std::string::npos && said.find("newer version")!=std::string::npos &&
                      !probe.valid && probe.error_message==said,
                      "refused with \""+word+"\": "+said+" | "+probe.error_message);
            };
            const auto with=[&](Json entry) { Json more=needs; more.push_back(std::move(entry)); return more; };
            refused(with({{"node",1000000},{"name","A new node"}}),"A new node");
            refused(with({{"node",dense},{"setting","a_new_setting"},{"name","Dense: A new setting"}}),"Dense: A new setting");
            refused(with({{"node",norm},{"setting","norm_type"},{"value","a_new_norm"},{"name","Normalization = A new norm"}}),"Normalization = A new norm");
            refused(with({{"weights",99},{"name","Float8 weights"}}),"Float8 weights");
            refused(with({{"weights",static_cast<int>(TensorDType::Int4)},{"name","Int4 weights"}}),"Int4 weights");
            refused(with({{"device","x"},{"node",dense},{"name","A new kind of need"}}),"A new kind of need");
            refused(with({{"name","Nothing asked"}}),"Nothing asked");
            refused(with("words"),"a part without a name");
            refused(Json::object(),"a list of needs in a form this version does not read");
            refused(with({{"node",1000001},{"name",std::string(500,'x')+"\n"}}),std::string(80,'x')+"....");
            Json many=needs;
            for(int i=0;i<8;++i) many.push_back({{"node",1000000+i},{"name","New node "+std::to_string(i)}});
            refused(many,"New node 5; and 2 more");
            // A value for a setting that takes any text is no choice to refuse
            Check(formats::MissingPackageNeeds(Json::array({{{"node",dense},{"setting","units"},{"value","12345"},{"name","x"}}})).empty(),
                  "a setting that takes any text takes any value");

            // A choice this version does not offer (an earlier spelling) is listed as the setting alone: a version
            // never writes a list it refuses itself
            const Json spelled=needs_of(root/"needs_spelled.cyxmodel",Json({{"nodes",Json::array({node(norm,{{"norm_type","an_earlier_spelling"}})})}}).dump());
            Check(std::any_of(spelled.begin(),spelled.end(),[&](Json entry) { entry.erase("name"); return entry==Json({{"node",norm},{"setting","norm_type"}}); }) &&
                  formats::MissingPackageNeeds(spelled).empty() &&
                  format.Extract((root/"needs_spelled.cyxmodel").string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes),
                  "a choice this version does not offer is listed without its value, and the package opens: "+spelled.dump());
            for(int type=-2;type<40;++type)
                Check(formats::ReadsWeightType(type)==(type==static_cast<int>(TensorDType::Float32) || type==static_cast<int>(TensorDType::Float64) ||
                          type==static_cast<int>(TensorDType::Int32) || type==static_cast<int>(TensorDType::Int64) || type==static_cast<int>(TensorDType::UInt8) ||
                          type==static_cast<int>(TensorDType::Float16) || type==static_cast<int>(TensorDType::BFloat16)),
                      "the weight types this version reads: "+std::to_string(type));

            // An entry whose numbers or words are of another type, or a number past an int, is not one this version has
            for(const Json& entry:{Json{{"node","x"},{"name","n"}},Json{{"node",dense},{"setting",5},{"name","n"}},
                                   Json{{"node",norm},{"setting","norm_type"},{"value",5},{"name","n"}},Json{{"weights","x"},{"name","n"}},
                                   Json{{"weights",0},{"setting","a"},{"name","n"}},Json{{"weights",4294967296LL},{"name","n"}},
                                   Json{{"node",4294967296LL+dense},{"name","n"}},Json{{"node",-4294967296LL+dense},{"name","n"}},
                                   Json{{"node",18446744073709551615ULL},{"name","n"}},Json{{"node",1.0},{"name","n"}},Json{{"weights",0.0},{"name","n"}}})
                Check(formats::MissingPackageNeeds(Json::array({entry}))==std::vector<std::string>{"n"},"an entry of another form is missing: "+entry.dump());
            // A long name is cut between letters, not inside one of several bytes
            refused(with({{"node",1000002},{"name",std::string(79,'x')+"\xC3\xA9\xC3\xA9\xC3\xA9"}}),std::string(79,'x')+"....");
            // Many missing parts are each named once, and quickly
            {
                Json many_needs=Json::array();
                for(int i=0;i<200000;++i) many_needs.push_back({{"node",2000000+i},{"name","part "+std::to_string(i%50000)}});
                Check(formats::MissingPackageNeeds(many_needs).size()==50000,"each missing name once");
            }
            // A setting only the screen reads is not listed; a setting at the value the node takes without it is not listed
            // either, and at any other value it is
            {
                auto& registry=NodeMetadataRegistry::Instance();
                if(!registry.IsInitialized()) registry.Initialize();
                const NodeMetadata* screen_node=nullptr; const ParameterDefinition* screen=nullptr;
                const NodeMetadata* absent_node=nullptr; const ParameterDefinition* absent=nullptr;
                for(const NodeMetadata* metadata:registry.GetAllMetadata()) {
                    const int type=static_cast<int>(metadata->type);
                    if(type<0 || type>=static_cast<int>(gui::NodeType::Unknown)) continue;
                    for(const ParameterDefinition& setting:metadata->parameters) {
                        if(!screen && setting.consumption==ParameterConsumption::UiOnly) { screen_node=metadata; screen=&setting; }
                        if(!absent && setting.consumption==ParameterConsumption::Runtime && !setting.absent_value.empty() &&
                           setting.absent_value!=setting.default_value) { absent_node=metadata; absent=&setting; }
                    }
                }
                Check(screen && absent,"the registry has a setting only the screen reads, and one with a value of its own when it is absent");
                const auto lists=[&](const NodeMetadata& of,const ParameterDefinition& setting,const std::string& value) {
                    Json graph_json; graph_json["nodes"]=Json::array({node(static_cast<int>(of.type),{{setting.name,value}})});
                    const Json listed=formats::PackageNeeds(graph_json.dump(),{});
                    return std::any_of(listed.begin(),listed.end(),[&](const Json& entry) { return entry.value("setting","")==setting.name; });
                };
                Check(!lists(*screen_node,*screen,"a value that is not its default"),"a setting only the screen reads is not listed: "+screen_node->name+" "+screen->name);
                Check(!lists(*absent_node,*absent,absent->absent_value) && lists(*absent_node,*absent,absent->default_value),
                      "the value a node takes without a setting is its default for the list: "+absent_node->name+" "+absent->name);
            }

            // A package of an earlier version says nothing about its needs, and opens
            auto earlier=assets;
            Json earlier_manifest=Json::parse(assets.at("manifest.json"));
            earlier_manifest.erase("needs");
            const std::string earlier_text=earlier_manifest.dump();
            earlier["manifest.json"]=std::vector<uint8_t>(earlier_text.begin(),earlier_text.end());
            const auto old=root/"needs_none.cyxmodel";
            CyxModelArchive::WriteBinary(old,earlier);
            Check(format.Extract(old.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{},&loaded_dtypes) && format.Probe(old.string()).valid,
                  "a package without needs opens as before: "+format.GetLastError());
            // Without its graph a package needs only its weights' types
            ExportOptions no_graph; no_graph.include_graph=false;
            Check(format.Create(file.string(),manifest,graph_of(1),config,nullptr,weights,shapes,nullptr,no_graph,&dtypes),format.GetLastError());
            const Json bare=Json::parse(CyxModelArchive::Read(file).at("manifest.json")).at("needs");
            Check(bare.size()==5 && std::all_of(bare.begin(),bare.end(),[](const Json& entry){ return entry.contains("weights"); }),
                  "without a graph only the weights' types: "+bare.dump());
        }
        const auto before_compress=Bytes(typed);
        options.compress=true;
        Check(!format.Create(typed.string(),manifest,graph,config,nullptr,weights,shapes,nullptr,options,&dtypes),"unimplemented compression must reject");
        Check(Bytes(typed)==before_compress,"failed compression changed existing model");
        const auto folder=root/"source.cyxmodel";
        CyxModelArchive::WriteDirectory(folder,inventory);
        Check(!ModelConverter::DirectoryToBinary(folder.string(),(root/"cancelled").string(),
            [](int,int,const std::string&){throw std::runtime_error("cancelled before publication");}),
            "cancelled conversion should fail");
        Check(!fs::exists(root/"cancelled"),"cancelled conversion published output");
        ConvertRoundtrip(folder,root);
        auto invalid=CyxModelArchive::Read(typed);
        invalid.at("weights/float32.bin").pop_back();
        CyxModelArchive::WriteBinary(bad,invalid);
        Check(!format.Extract(bad.string(),manifest,graph,config,nullptr,loaded,loaded_shapes,nullptr,{}),"invalid tensor byte count accepted");
        modified=original; modified[4]=2; Put(bad,modified);
        Check(!ModelConverter::BinaryToDirectory(bad.string(),(root/"legacy").string()),"lossy v2 conversion accepted");
        Check(!fs::exists(root/"legacy"),"failed v2 conversion created output");
        fs::remove_all(root);
        std::cout<<"CyxModel archive, typed export and conversion tests passed\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
