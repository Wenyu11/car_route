"""CARLA hosts the physical cone actors. Motion and clearance use measured geometry."""
import math

import carla
import numpy as np

from carroute.simulated.placement import map_name, placement


class Scene:
    def __init__(self, cfg, host, port, town, watch=False):
        self.client = carla.Client(host, port)
        self.client.set_timeout(15.)
        client, server = self.client.get_client_version(), self.client.get_server_version()
        if (client, server) != ("0.9.16", "0.9.16"):
            raise RuntimeError(f"Expected 0.9.16, client={client} server={server}")
        self.world = self.client.get_world()
        road = self.world.get_map()
        settings = dict(cfg["carla"])
        if town:
            settings["town"] = town
        origin, source = placement(road, settings, cfg["scenario"], carla.Location)
        self.info = dict(client=client, server=server, town=map_name(road.name),
                         synchronous=self.world.get_settings().synchronous_mode,
                         origin=origin, source=source)
        self.watch = watch
        self.previous_camera = None
        self.actors = []
        self.angle = math.radians(origin["yaw"])
        c, s = math.cos(self.angle), math.sin(self.angle)
        self.axes = np.array([[c, -s], [-s, -c]])
        self.corner = np.array([origin["x"], -origin["y"]]) + self.axes[0]*cfg["scenario"]["entry_len"]
        self.z = origin["z"]

    def clear(self):
        if self.actors:
            results = self.client.apply_batch_sync([carla.command.DestroyActor(i) for i in self.actors], False)
            self.actors = [i for i, r in zip(self.actors, results) if r.error]
            if self.actors:
                raise RuntimeError(f"Failed to remove {len(self.actors)} cone actors")

    def close(self):
        try:
            self.clear()
        finally:
            if self.previous_camera is not None:
                self.world.get_spectator().set_transform(self.previous_camera)

    def place(self, points):
        self.clear()
        if self.info["synchronous"]:
            raise RuntimeError("Use an idle asynchronous CARLA instance")
        if self.watch and self.previous_camera is None:
            camera = self.world.get_spectator()
            self.previous_camera = camera.get_transform()
            center = self.corner - 3.5*self.axes[0]
            camera.set_transform(carla.Transform(
                carla.Location(*center, self.z+24.), carla.Rotation(pitch=-90.)))
        target = points @ self.axes + self.corner
        bp = self.world.get_blueprint_library().find("static.prop.trafficcone01")
        jobs = [carla.command.SpawnActor(bp, carla.Transform(carla.Location(x, y, self.z)))
                for x, y in target]
        result = self.client.apply_batch_sync(jobs, False)
        self.actors = [r.actor_id for r in result if not r.error]
        if len(self.actors) != len(points):
            raise RuntimeError("Cone placement failed. Check for occupied or uneven ground.")
        for _ in range(10):
            frame = self.world.wait_for_tick(5.)
            actors = [frame.find(i) for i in self.actors]
            if all(actors):
                break
        else:
            raise RuntimeError("Missing CARLA actors")
        self.target = target
        return self.observe()

    def observe(self):
        frame = self.world.get_snapshot()
        actors = [frame.find(i) for i in self.actors]
        if not all(actors):
            raise RuntimeError("A cone disappeared during the episode")
        locs = [a.get_transform().location for a in actors]
        measured = np.array([(p.x, p.y) for p in locs])
        if np.linalg.norm(measured-self.target, axis=1).max() > .02:
            raise RuntimeError("Cone positions differ from requested layout")
        return (measured - self.corner) @ self.axes.T

    def draw(self, pose, vehicle):
        # A debug outline avoids substituting a different CARLA chassis.
        if not self.watch:
            return
        xy = pose[:2] + vehicle.offset*np.array([math.cos(pose[2]), math.sin(pose[2])])
        x, y = xy @ self.axes + self.corner
        box = carla.BoundingBox(carla.Location(x, y, self.z+vehicle.height/2),
                                carla.Vector3D(vehicle.length/2, vehicle.width/2, vehicle.height/2))
        self.world.debug.draw_box(box, carla.Rotation(yaw=-math.degrees(self.angle+pose[2])),
                                  thickness=.04, color=carla.Color(0, 210, 170), life_time=.12)
        self.world.wait_for_tick(5.)
