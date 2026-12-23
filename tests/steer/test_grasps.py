import numpy as np
from scipy.spatial.transform import Rotation

from reframe.steer.grasps import approach, closings, first_closing, well_placed


def test_closing_point_in_the_object_frame():
    turn = Rotation.from_euler("z", 90, degrees=True)
    obs = np.zeros((6, 23))
    obs[:, 9:12] = [0.2, 0.1, 0.85]
    obs[:, 12:16] = turn.as_quat()
    obs[:, :3] = obs[:, 9:12] + turn.apply([0.06, 0.0, 0.01])               # 6 cm along the object's own x axis
    obs[:, 7], obs[:, 8] = 0.04, -0.04
    obs[3:, 7], obs[3:, 8] = 0.02, -0.02
    phase = np.array([0, 1, 1, 1, 2, 3])
    k, p = first_closing(obs, phase)
    assert k == 3 and np.allclose(p, [0.06, 0.0, 0.01])
    assert first_closing(obs, np.zeros(6, int)) is None                      # closing far from the object does not count
    path, closed = approach(obs, phase)
    assert closed and len(path) == 4 and np.allclose(path[-1], p) and not approach(obs, np.zeros(6, int))[1]
    P, L, S = closings([(obs, phase, True), (obs, np.zeros(6, int), False)])
    assert np.isnan(P[1]).all() and L.tolist() == [True, False] and S.tolist() == [True, False]


def test_where_the_object_is_meant_to_be_held():
    assert well_placed([0.01, 0.01, 0.02], "can") and not well_placed([0.01, 0.01, 0.035], "can") and not well_placed([0.03, 0, 0.02], "can")
    assert well_placed([0.06, -0.01, 0.0], "square") and not well_placed([0.03, 0, 0], "square") and not well_placed(None, "square")
