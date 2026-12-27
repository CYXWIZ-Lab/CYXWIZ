#include "../src/core/formats/cyxmodel_archive.h"
#include "../src/core/formats/cyxmodel_format.h"
#include "../src/core/formats/half_precision.h"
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
