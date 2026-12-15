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
    parser.add_argument("--profiles", action="store_true")
    parser.add_argument("--pipeline", action="store_true")
    parser.add_argument("--verify-release", action="store_true", help="Check release controls after an offline recipe")
    parser.add_argument("--recipe", type=Path, help="Re-import a synthetic Studio trial into a fresh workspace")
    args = parser.parse_args()
    if args.verify_release and (not args.recipe or args.carla_port):
        parser.error("--verify-release requires a local offline --recipe")
    torch.set_num_threads(3)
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
            target = "profiles.mjs" if args.profiles else "workflow.mjs"
            if args.pipeline:
                target = "pipeline.mjs"
            if args.recipe:
                env["STUDIO_RECIPE"] = str(args.recipe.resolve(strict=True))
                target = "replay.mjs"
            if args.verify_release:
                env["STUDIO_VERIFY_RELEASE"] = "1"
            subprocess.run(["node", target], cwd="studio", env=env, check=True)
        finally:
            server.should_exit = True
            thread.join()


if __name__ == "__main__":
    main()
