import carla, time, sys

HOST = "127.0.0.1"
PORT = 2000
TOTAL = float(sys.argv[1]) if len(sys.argv) > 1 else 180.0
INTERVAL = 5.0


def main():
    c = carla.Client(HOST, PORT)
    c.set_timeout(8.0)
    start = time.time()
    last = -1
    while time.time() - start < TOTAL:
        try:
            w = c.get_world()
            n = len(w.get_actors())
            if n != last:
                print("WORLD OK, actors=%d  (t=%.0fs)" % (n, time.time() - start), flush=True)
                last = n
            if n > 0:
                try:
                    m = w.get_map()
                    print("MAP OK, name=%s" % m.name, flush=True)
                except Exception as e:
                    print("MAP FAIL: %r" % (e,), flush=True)
                print("READY", flush=True)
                return 0
        except Exception:
            pass
        time.sleep(INTERVAL)
    print("TIMEOUT after %.0fs" % (time.time() - start), flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
