#include "carroute/steering.hpp"
#include <json.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using Json=nlohmann::json;

int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>3) throw std::runtime_error("Usage: carroute_replay PACKAGE [cpu|cuda|tensorrt]");
        const std::filesystem::path root(argv[1]);
        const std::string provider=argc==3 ? argv[2] : "cpu";
        carroute::Steering policy(root,provider);
        std::ifstream input(root/"replay.json");
        Json samples;
        input >> samples;
        std::vector<double> latency;
        std::array<double,4> error{};
        for(const auto& sample : samples) {
            const auto& row=sample.at("frame");
            carroute::Frame frame;
            frame.episode_id=row.at("episode_id");
            frame.ts_us=row.at("ts_us");
            frame.pose_ts_us=row.at("pose_ts_us").get<std::int64_t>();
            frame.rear_pose_dr=row.at("rear_pose_dr").get<std::array<double,3>>();
            frame.cones_dr=row.at("cones_dr").get<std::vector<carroute::Point>>();
            auto begin=std::chrono::steady_clock::now();
            auto result=policy.push(frame);
            auto elapsed=std::chrono::steady_clock::now()-begin;
            if(result.status!=sample.at("status") || result.valid()==sample.at("target_deg").is_null())
                throw std::runtime_error("Replay status mismatch");
            if(!result.valid()) continue;
            latency.push_back(std::chrono::duration<double,std::milli>(elapsed).count());
            for(int j=0;j<4;++j) {
                const double ref=sample.at("target_deg").at(j);
                error[j]=std::max(error[j],std::abs((*result.target_deg)[j]-ref));
            }
        }
        if(latency.empty()) throw std::runtime_error("No successful inference");
        std::sort(latency.begin(),latency.end());
        auto pct=[&](double q) {return latency.at(static_cast<std::size_t>(std::ceil(q*latency.size()))-1);};
        std::cout<<Json{{"provider",provider},{"frames",samples.size()},{"predictions",latency.size()},
                        {"max_error_deg",error},{"smoke_latency_ms",{{"p50",pct(.5)},{"p95",pct(.95)},{"p99",pct(.99)}}}}.dump(2)<<'\n';
        if(*std::max_element(error.begin(),error.end())>1.e-4) throw std::runtime_error("FP32 parity failed");
        return 0;
    } catch(const std::exception& exc) {
        std::cerr<<exc.what()<<'\n';
        return 1;
    }
}
