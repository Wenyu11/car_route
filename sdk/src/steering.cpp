#include "carroute/steering.hpp"
#include <onnxruntime_cxx_api.h>
#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/sha.h>
#endif

namespace carroute {
namespace {
using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;
constexpr std::array<const char*, 4> wheels{"FL", "FR", "RL", "RR"};
constexpr std::array<const char*, 3> inputs{"bev_history", "motion", "previous_target_deg"};
constexpr std::array<const char*, 1> outputs{"target_deg"};
const Shape bev_shape{1,4,1,96,96}, motion_shape{1,4,5}, angles_shape{1,4};
constexpr double tolerance = 1.e-4;
constexpr double rad = 3.14159265358979323846 / 180.;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    require(file.good(), "Cannot open package file");
    std::ostringstream data;
    data << file.rdbuf();
    require(!file.bad() && data.good(), "Cannot read package file");
    return data.str();
}

std::string sha256(const std::string& raw) {
    unsigned char result[32]{};
#ifdef _WIN32
    require(raw.size() <= std::numeric_limits<ULONG>::max(), "Model too large");
    BCRYPT_ALG_HANDLE alg = nullptr;
    require(BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0,
            "Cannot open SHA-256 provider");
    const auto status = BCryptHash(alg, nullptr, 0,
        reinterpret_cast<PUCHAR>(const_cast<char*>(raw.data())), static_cast<ULONG>(raw.size()), result, 32);
    BCryptCloseAlgorithmProvider(alg, 0);
    require(status == 0, "Cannot hash model");
#else
    require(SHA256(reinterpret_cast<const unsigned char*>(raw.data()), raw.size(), result) != nullptr,
            "Cannot hash model");
#endif
    std::ostringstream hex;
    for (auto b : result) hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
    return hex.str();
}

Ort::SessionOptions options(const std::string& provider) {
    require(provider=="cpu" || provider=="cuda" || provider=="tensorrt", "Unknown execution provider");
    Ort::SessionOptions opt;
    opt.SetIntraOpNumThreads(1);
    auto list = Ort::GetAvailableProviders();
    auto enabled = [&](const char* id) {
        return std::find(list.begin(),list.end(),id)!=list.end();
    };
    if (provider=="tensorrt") {
        require(enabled("TensorrtExecutionProvider"), "TensorRT EP unavailable");
        OrtTensorRTProviderOptions trt{};
        opt.AppendExecutionProvider_TensorRT(trt);
    }
    if (provider!="cpu") {
        require(enabled("CUDAExecutionProvider"), "CUDA EP unavailable");
        OrtCUDAProviderOptions cuda{};
        opt.AppendExecutionProvider_CUDA(cuda);
    }
    return opt;
}

Grid grid_from(const Json& cfg) {
    const auto& s = cfg.at("sensor");
    const auto& sampling = cfg.at("sampling");
    require(cfg.at("format")=="carroute-steering-v1" && cfg.at("architecture")=="steering_cnn_gru_v1" &&
            cfg.at("wheels")==Json(wheels) && cfg.at("positive")=="left" && cfg.at("angle_unit")=="degree" &&
            cfg.at("dtype")=="float32" && cfg.at("order")=="oldest_to_newest" && cfg.at("opset")==17 &&
            cfg.at("motion")==Json::array({"dx_m","dy_m","sin_delta_yaw","cos_delta_yaw","dt_s"}) &&
            sampling.at("window")==4 && sampling.at("period_us")==100000 && sampling.at("max_gap_us")==150000 &&
            sampling.at("heading_format")=="xy_deg" && s.at("bev_h")==96 && s.at("bev_w")==96,
            "Incompatible package semantics");
    return {s.at("x_min"),s.at("x_max"),s.at("y_min"),s.at("y_max")};
}

void check_model(const Ort::Session& session,const Json& cfg) {
    Ort::AllocatorWithDefaultOptions alloc;
    auto embedded=session.GetModelMetadata().LookupCustomMetadataMapAllocated("carroute.contract",alloc);
    require(embedded && Json::parse(embedded.get())==cfg, "ONNX and manifest disagree");
    require(session.GetInputCount()==3 && session.GetOutputCount()==1, "Unexpected tensor count");
    auto check = [&](const Ort::TypeInfo& info,const Shape& expected) {
        auto tensor=info.GetTensorTypeAndShapeInfo();
        require(tensor.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
                tensor.GetShape()==expected, "Unexpected tensor shape or type");
    };
    for(std::size_t i=0;i<inputs.size();++i) {
        auto key=session.GetInputNameAllocated(i,alloc);
        require(std::string(key.get())==inputs[i], "Unexpected input name");
        check(session.GetInputTypeInfo(i), i==0 ? bev_shape : (i==1 ? motion_shape : angles_shape));
    }
    auto name=session.GetOutputNameAllocated(0,alloc);
    require(std::string(name.get())==outputs[0], "Unexpected output name");
    check(session.GetOutputTypeInfo(0), angles_shape);
}

// Least-squares consistency check for a common, no-slip twist. The SDK
// reports raw requested wheel angles, never an independently clipped quartet.
struct Geometry {
    std::array<double,4> x{}, y{}, low{}, high{};
    bool front;
    explicit Geometry(const Json& v) : front(v.value("front_only",false)) {
        double base=v.at("wheelbase"), f=v.at("front_track"), r=v.at("rear_track");
        require(base>0 && f>0 && r>0,"Invalid vehicle dimensions");
        x={base,base,0,0};
        y={f/2,-f/2,r/2,-r/2};
        for(int i=0;i<(front ? 2 : 4);++i) {
            const auto& limit=v.at("steering").at(wheels[i]);
            low[i]=limit.at("min_deg");
            high[i]=limit.at("max_deg");
            require(-90<low[i] && low[i]<0 && 0<high[i] && high[i]<90,"Invalid wheel bounds");
        }
    }

    void validate(const Angles& a) const {
        double aa=0, ab=0, at=0, bt=0;
        for(int i=0;i<4;++i) {
            require(std::isfinite(a[i]) && a[i]>=low[i]-tolerance && a[i]<=high[i]+tolerance,
                    "Wheel request outside contract");
            double t=std::tan(a[i]*rad), b=x[i]+y[i]*t;
            aa+=b*b; ab+=b; at+=b*t; bt+=t;
        }
        const double k=front ? at/aa : (4*at-ab*bt)/(4*aa-ab*ab);
        const double v=front ? 0. : (bt-k*ab)/4;
        double scale=1.;
        for(int i=0;i<4;++i) {
            require(1-y[i]*k>0,"Invalid steering geometry");
            for(int sign : {1,-1}) {
                const double b=std::tan((sign>0 ? high[i] : low[i])*rad);
                const double lhs=sign*((x[i]+b*y[i])*k+v);
                if(lhs>sign*b) scale=std::min(scale,sign*b/lhs);
            }
        }
        for(int i=0;i<4;++i) {
            double angle=std::atan2(scale*(v+x[i]*k),1-y[i]*k*scale)/rad;
            require(std::abs(angle-a[i])<=tolerance,"Inconsistent wheel requests");
        }
    }
};

template<std::size_t N>
Ort::Value tensor(const Ort::MemoryInfo& mem,std::array<float,N>& buffer,const Shape& shape) {
    return Ort::Value::CreateTensor<float>(mem,buffer.data(),buffer.size(),shape.data(),shape.size());
}
}  // namespace

struct Steering::Impl {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING,"carroute"};
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    Window window;
    Geometry geometry;
    Angles previous{};

    Impl(const Json& manifest,const std::string& model,const std::string& provider,const std::string& expected)
        : window(grid_from(manifest.at("contract"))), geometry(manifest.at("contract").at("vehicle")) {
        auto hash=sha256(model);
        require(hash==manifest.at("onnx_sha256") && (expected.empty() || expected==hash), "Model digest mismatch");
        session=Ort::Session(env,model.data(),model.size(),options(provider));
        check_model(session,manifest.at("contract"));
    }

    Angles infer() {
        std::array<Ort::Value,3> in{tensor(memory,window.bev,bev_shape),
            tensor(memory,window.motion,motion_shape),tensor(memory,previous,angles_shape)};
        Angles angles{};
        auto out=tensor(memory,angles,angles_shape);
        session.Run(Ort::RunOptions{nullptr},inputs.data(),in.data(),in.size(),outputs.data(),&out,1);
        geometry.validate(angles);
        return angles;
    }
};

Steering::Steering(const std::filesystem::path& folder,const std::string& provider,
                   const std::string& expected)
    : impl_(std::make_unique<Impl>(Json::parse(read_file(folder/"manifest.json")),
                                 read_file(folder/"steering.onnx"),provider,expected)) {}
Steering::~Steering() = default;

void Steering::reset() noexcept {
    impl_->window.reset();
    impl_->previous.fill(0);
}

Request Steering::push(const Frame& frame) {
    try {
        auto status=impl_->window.push(frame);
        Request result{frame.episode_id,frame.ts_us,status,std::nullopt};
        if(status=="ok") {
            impl_->previous=impl_->infer();
            result.target_deg=impl_->previous;
        } else if(status!="late") {
            impl_->previous.fill(0);
        }
        return result;
    } catch(...) {
        reset();
        throw;
    }
}
}  // namespace carroute
