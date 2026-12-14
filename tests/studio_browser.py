"""Exercise the complete browser flow without modifying an existing workspace."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from threading import Thread
import time

import torch
import uvicorn

from carroute.common.config import load_config
from carroute.data.drives import load_drives
from carroute.studio.server import create_app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--carla-port", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg = load_config("configs/four_wheel.yaml")
    with TemporaryDirectory() as tmp, socket.socket() as sock:
        app = create_app(cfg, load_drives(cfg, [], 4), Path(tmp), 1, carla_port=args.carla_port)
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]})
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            env = dict(os.environ, STUDIO_PORT=str(sock.getsockname()[1]),
                       STUDIO_MODE="carla" if args.carla_port else "offline")
            subprocess.run(["node", "workflow.mjs"], cwd="studio", env=env, check=True)
        finally:
            server.should_exit = True
            thread.join()


if __name__ == "__main__":
    main()
