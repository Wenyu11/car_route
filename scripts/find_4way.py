"""寻找 4 向路口：在候选点沿 4 个方向直行测开放距离，找出可双向转弯的交叉口。"""
import sys, time
import carla


def measure(w, bplib, x, y, yaw, secs=4.0):
    """从 (x,y) 沿 yaw 直行，返回最大位移(m)；spawn 失败返回 -1。"""
    bp = bplib.find("vehicle.tesla.model3")
    bp.set_attribute("role_name", "hero")
    loc = carla.Location(x=x, y=y, z=0.3)
    rot = carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)
    try:
        v = w.spawn_actor(bp, carla.Transform(loc, rot))
    except Exception:
        return -1
    col = w.spawn_actor(bplib.find("sensor.other.collision"), carla.Transform(), attach_to=v)
    hit = {"f": False}
    col.listen(lambda ev: hit.__setitem__("f", True))
    v.apply_control(carla.VehicleControl(throttle=0.6, steer=0.0))
    t0 = time.time()
    maxd = 0.0
    while time.time() - t0 < secs:
        time.sleep(0.2)
        tr = v.get_transform()
        d = ((tr.location.x - x) ** 2 + (tr.location.y - y) ** 2) ** 0.5
        if d > maxd:
            maxd = d
        if hit["f"]:
            break
    v.destroy()
    col.destroy()
    return maxd


def main():
    c = carla.Client("127.0.0.1", 2000)
    c.set_timeout(10.0)
    w = None
    for _ in range(20):
        try:
            w = c.get_world()
            if len(w.get_actors()) > 0:
                break
        except Exception:
            pass
        time.sleep(2.0)
    if w is None:
        print("world not ready")
        return 1
    bplib = w.get_blueprint_library()

    # 候选交叉口：沿主路 x=380 南北扫 + 已知 T 字口附近
    pts = []
    for y in range(-340, -40, 50):
        pts.append((380.0, float(y)))
    for x in (320.0, 420.0, 460.0):
        pts.append((x, -157.0))

    seen = set()
    for (x, y) in pts:
        if (x, y) in seen:
            continue
        seen.add((x, y))
        # CARLA: yaw 0=+x(东) 90=+y(南) 180=-x(西) -90=-y(北)
        e = measure(w, bplib, x, y, 0.0)
        s = measure(w, bplib, x, y, 90.0)
        wst = measure(w, bplib, x, y, 180.0)
        n = measure(w, bplib, x, y, -90.0)
        ok = "4WAY" if (e > 12 and s > 12 and wst > 12 and n > 12) else ""
        print("pt(%.0f,%.0f) E=%5.1f S=%5.1f W=%5.1f N=%5.1f %s" % (x, y, e, s, wst, n, ok), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
