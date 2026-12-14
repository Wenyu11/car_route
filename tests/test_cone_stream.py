"""Synthetic frames only. No dependencies on real vehicle files."""
import numpy as np

from carroute.common.config import load_config
from carroute.common.geometry import to_ego_frame
from carroute.perception.cone_stream import ConeStream, cone_xy


def stream():
    return ConeStream(load_config("configs/real.yaml")["sensor"], window=3, max_gap_us=120000)


def test_unordered_matches_training():
    xy = [[3.2, 1.1], [8.1, -1.2], [4.6, -1.5]]
    expected = stream().push(1, 100, xy).bev
    a = stream().push(1, 100, xy[::-1] + [xy[0]])
    assert a.status == "ok"
    np.testing.assert_array_equal(a.bev, expected)
    np.testing.assert_array_equal(a.history[0], expected)


def test_planar_extrinsics_units_and_axes():
    a = cone_xy([[3000, 1000, 200]], unit="mm", y_right=True, source_pose=(1., 2., np.pi/2))
    np.testing.assert_allclose(a, [[2., 5.]])
    for bad in ([1., 2.], [[1., 2., 3., 4.]], [[1., np.inf]]):
        with np.testing.assert_raises(ValueError):
            cone_xy(bad)


def test_outages_causality_and_resets():
    s = stream()
    p = [[3., 1.]]
    for t in range(4):
        a = s.push(1, t, p)
    assert a.offsets_us == (-2, -1, 0) and not a.aligned
    assert s.push(1, 1, p).status == "late"
    assert s.push(1, 3, p).bev is None
    assert s.push(1, 4, p).offsets_us == (-2, -1, 0)
    assert len(s.push(1, 150000, p).history) == 1
    assert len(s.push(2, 0, p).history) == 1
    for i, (points, status) in enumerate([([], "empty"), ([[99, 9]], "outside"),
                                          ([[np.nan, 2]], "invalid"), ([[1]], "invalid")]):
        a = s.push(2, 2*i+1, points)
        assert a.status == status and a.bev is None and a.history is None
        assert len(s.push(2, 2*i+2, p).history) == 1
    assert len(s.push(2, 10, p, ego_pose=(0, 0, 0)).history) == 1
    assert len(s.push(2, 11, p).history) == 1


def test_motion_compensation_translation_and_rotation():
    s = stream()
    s.push(1, 0, [[3.2, 2.3]], ego_pose=(0, 0, 0))
    a = s.push(1, 10, [[2.3, -2.2]], ego_pose=(1, 0, np.pi/2))
    assert a.aligned and a.offsets_us == (-10, 0)
    np.testing.assert_array_equal(a.history[0], a.bev)
    a.points[:] = 0
    b = s.push(1, 20, [[3.2, 2.3]], ego_pose=(0, 0, 0))
    np.testing.assert_array_equal(b.history[1], b.bev)


def test_dr_global_to_rear_axes_and_heading_conventions():
    for heading, unit in ((np.pi/2, "xy_rad"), (90., "xy_deg"), (0., "compass_deg_enu")):
        a = stream().push_dr(7, 100000, rear_pose_dr=(100., -60., heading),
                             cones_dr=[[98., -55., 0.2], [103., -53., .1]],
                             heading_format=unit, pose_ts_us=100000)
        assert a.status == "ok" and a.aligned
        np.testing.assert_allclose(a.points, [[5., 2.], [7., -3.]], atol=1e-10)
        np.testing.assert_array_equal(a.motion, [[0., 0., 0., 1., 0.]])
    with np.testing.assert_raises(ValueError):
        stream().push_dr(7, 0, rear_pose_dr=(0, 0, 1), cones_dr=[], heading_format=None)


def test_dr_history_is_causal_and_map_independent():
    rng = np.random.default_rng(554)
    for sign in (-1, 1):
        dr, ref, other = stream(), stream(), stream()
        for i in range(8):
            ts = i * 100000
            pose = np.array([12.1 + .1*i, -3.4 + .03*i, sign*i*.14])
            points = rng.uniform([12., -6.], [17., -1.], size=(i+5, 2))
            current = dr.push_dr(5, ts, rear_pose_dr=pose, cones_dr=points, heading_format="xy_rad")
            xy = to_ego_frame(points, pose[:2], pose[2])
            expected = ref.push(5, ts, xy, ego_pose=pose)
            rotated = np.column_stack((-points[:, 1]+200, points[:, 0]-80))
            shifted = other.push_dr(5, ts, rear_pose_dr=(200-pose[1], pose[0]-80, pose[2]+np.pi/2),
                                    cones_dr=rotated[::-1], heading_format="xy_rad")
            assert current.status == "ok" and current.aligned
            for check in (expected, shifted):
                np.testing.assert_array_equal(current.history, check.history)
                np.testing.assert_allclose(current.motion, check.motion, atol=1e-6)
            assert len(current.history) == min(3, i+1)
        np.testing.assert_allclose(current.motion[:, 4], [-.2, -.1, 0.], atol=1e-6)
        np.testing.assert_allclose(current.motion[0, 2:4], [np.sin(-sign*.28), np.cos(.28)], atol=1e-6)


def test_dr_time_alignment_and_outages():
    s = stream()
    kw = dict(rear_pose_dr=(101, 200, 0), cones_dr=[[104.25, 201.2]], heading_format="xy_rad")
    s.push_dr(7, 0, **kw)
    a = s.push_dr(7, 100000, **{**kw, "rear_pose_dr": (101.17, 200, 0)})
    np.testing.assert_allclose(a.motion[0], [-.17, 0., 0., 1., -.1], atol=1e-6)
    assert np.array_equal(a.history[0], a.history[1])
    b = s.push_dr(7, 200000, **kw, pose_ts_us=210000)
    assert b.status == "unsynced" and b.motion is None and b.bev is None
    assert s.push_dr(7, 300000, **kw).offsets_us == (0,)
    assert s.push_dr(7, 500000, **kw).offsets_us == (0,)
    assert s.push_dr(7, 600000, **{**kw, "cones_dr": []}).status == "empty"
    assert s.push_dr(7, 700000, **{**kw, "rear_pose_dr": None}).status == "invalid"
    assert s.push_dr(8, 0, **kw).offsets_us == (0,)


def test_dr_degrees_heading_wrap():
    s = stream()
    for i, angle in enumerate((359., 0., 1.)):
        obs = s.push_dr(1, i*100000, rear_pose_dr=(125., 98., angle),
                        cones_dr=[[130., 100.]], heading_format="xy_deg")
        if i == 1:
            np.testing.assert_allclose(obs.points, [[5., 2.]])
    expected = np.deg2rad([-2., -1., 0.])
    np.testing.assert_allclose(obs.motion[:, 2], np.sin(expected), atol=1e-6)
    np.testing.assert_allclose(obs.motion[:, 3], np.cos(expected), atol=1e-6)
    np.testing.assert_array_equal(obs.history[0], obs.history[2])
