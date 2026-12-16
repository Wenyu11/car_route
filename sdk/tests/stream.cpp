#include "carroute/steering.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

void check(bool value) {
    if(!value) throw std::runtime_error("Bad stream state");
}

int main() {
    carroute::Window w({-6,16,-16,16});
    carroute::Frame f{1,0,{0,0,0},{{16,-16},{-6,16},{1,0}},std::nullopt};
    for(int i=0;i<4;++i) {
        f.ts_us+=100000;
        check(w.push(f)==(i==3 ? "ok":"warming_up"));
    }
    check(w.bev[0]==1 && w.bev[96*96-1]==1 && w.bev[65*96+48]==1);
    check(w.motion[4]==-.3f && w.motion[18]==1 && w.motion[19]==0);
    check(w.push(f)=="late");
    f.ts_us+=150000;
    f.rear_pose_dr={0,0,90};
    check(w.push(f)=="ok" && std::abs(w.motion[2]+1)<1.e-6f);
    f.ts_us+=150001;
    check(w.push(f)=="warming_up");
    f.ts_us+=100000;
    f.pose_ts_us=f.ts_us-1;
    check(w.push(f)=="unsynced");
    f.pose_ts_us.reset();
    f.ts_us+=100000;
    f.cones_dr.clear();
    check(w.push(f)=="empty");
    f.ts_us+=100000;
    f.cones_dr={{999,999}};
    check(w.push(f)=="outside");
    f.ts_us+=100000;
    f.cones_dr={{std::numeric_limits<double>::quiet_NaN(),0}};
    check(w.push(f)=="invalid");
    f.episode_id++;
    f.ts_us=0;
    f.cones_dr={{1,1}};
    check(w.push(f)=="warming_up");
}
