"""CARLA 冒烟：验证连接、锥桶蓝图、坐标系符号。

用途：装好 CARLA 0.9.15 并启动服务端后运行，打印实测位置/航向，
据此校准 carroute/env/carla_backend.py 的 CARLA_Y_SIGN / CARLA_YAW_SIGN。
"""
import sys
import time


def main():
    try:
        import carla
    except ImportError:
        print("未安装 carla 客户端：先运行 scripts/install_carla.ps1")
        return 2

    host = "127.0.0.1"
    port = 2000
    client = carla.Client(host, port)
    client.set_timeout(120.0)

    # 0.9.15 服务端：新客户端首次 get_world() 常抛空 RuntimeError，
    # 需重试直到流式会话建立（约 10s）。
    world = None
    for _ in range(30):
        try:
            world = client.get_world()
            if world is not None and len(world.get_actors()) > 0:
                break
        except Exception:
            pass
        time.sleep(2.0)

    if world is None:
        print(f"无法连接 CARLA 服务端 {host}:{port}: 世界未就绪")
        return 1
    try:
        map_name = world.get_map().name
    except Exception:
        map_name = "(get_map 不可用)"
    print(f"get_world map={map_name} actors={len(world.get_actors())}")

    bplib = world.get_blueprint_library()
    for name in ["static.prop.trafficcone01", "static.prop.trafficcone02", "static.prop.trafficcone"]:
        try:
            bp = bplib.find(name)
            print(f"blueprint {name}: OK")
        except IndexError:
            print(f"blueprint {name}: MISSING")

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    world.apply_settings(settings)

    bp = bplib.find("vehicle.tesla.model3")
    t0 = carla.Transform(carla.Location(0, 0, 0.3), carla.Rotation(yaw=0))
    v = world.spawn_actor(bp, t0)
    try:
        # 直行 20 步：观察前进方向是否沿 +x
        for _ in range(20):
            v.apply_control(carla.VehicleControl(throttle=0.5))
            world.tick()
        t = v.get_transform()
        print(f"直行后: loc=({t.location.x:.2f},{t.location.y:.2f}) yaw={t.rotation.yaw:.1f}  (期望 x>0, y≈0)")

        # 左打满方向 20 步：观察 yaw 变化符号
        for _ in range(20):
            v.apply_control(carla.VehicleControl(throttle=0.2, steer=1.0))
            world.tick()
        t = v.get_transform()
        print(f"左转后: loc=({t.location.x:.2f},{t.location.y:.2f}) yaw={t.rotation.yaw:.1f}  (判断 yaw 符号)")

        # 在一个已知规划器点 (x=3, y=2) 放锥桶，读回 CARLA 坐标判断 Y 符号
        cone_bp = None
        for name in ["static.prop.trafficcone01", "static.prop.trafficcone02"]:
            try:
                cone_bp = bplib.find(name)
                break
            except IndexError:
                continue
        if cone_bp:
            c = world.spawn_actor(cone_bp, carla.Transform(carla.Location(3, 2, 0), carla.Rotation()))
            ct = c.get_transform()
            print(f"锥桶 planner(3,2) -> CARLA loc=({ct.location.x:.2f},{ct.location.y:.2f})  (判断 Y 符号)")
            c.destroy()
    finally:
        v.destroy()
        settings.synchronous_mode = False
        world.apply_settings(settings)

    print("冒烟完成：据上修改 carla_backend.py 中的 CARLA_Y_SIGN / CARLA_YAW_SIGN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
