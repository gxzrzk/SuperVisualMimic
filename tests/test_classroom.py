from itertools import combinations, product

import mujoco
import numpy as np
import torch

from supervisualmimic.scripts.preview_classroom import export_xml
from supervisualmimic.terrain import classroom
from supervisualmimic.terrain.command import load_terrain_table
from supervisualmimic.terrain.depth import cast_rays


def test_static_xml(tmp_path):
  path = tmp_path / "classroom.xml"
  export_xml(path)
  model = mujoco.MjModel.from_xml_path(str(path))
  assert model.ngeom == 19 and model.nbody == 1 and model.njnt == 0
  assert np.all(model.geom_contype == 1) and np.all(model.geom_conaffinity == 1)
  np.testing.assert_allclose(model.geom_friction, [[1, 0.005, 0.0001]] * 19)
  floor = model.geom("classroom_floor")
  np.testing.assert_allclose(floor.pos, [0, 0, -0.05])
  np.testing.assert_allclose(floor.size * 2, [10, 10, 0.1])
  stations = [-3.2, 0, 3.2]
  for i, (y, x) in enumerate(product(stations, repeat=2), 1):
    desk = model.geom(f"classroom_desk_{i:02d}")
    chair = model.geom(f"classroom_chair_{i:02d}")
    np.testing.assert_allclose(desk.pos, [x, y - 0.4, 0.38])
    np.testing.assert_allclose(chair.pos, [x, y + 0.55, 0.41])
    np.testing.assert_allclose(desk.size * 2, [1.2, 0.8, 0.76])
    np.testing.assert_allclose(chair.size * 2, [0.5, 0.5, 0.82])
  for a, b in combinations(range(1, 19), 2):
    distance = np.abs(model.geom_pos[a] - model.geom_pos[b])
    assert np.any(distance > model.geom_size[a] + model.geom_size[b])


def test_clip_geometry(tmp_path):
  boxes = classroom.terrain_boxes()
  assert boxes.shape == (18, 10, 10)
  path = tmp_path / "classroom__test.npz"
  np.savez(path, terrain_boxes=boxes)
  table = load_terrain_table(str(path), classroom.BOX_POOL_SIZE, "cpu")
  assert table.shape == (1, 10, 18, 10)
  for variant in table[0]:
    np.testing.assert_array_equal(variant.numpy(), classroom.depth_boxes()[1:])


def test_depth_matches_mujoco():
  model = classroom.build_spec().compile()
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  points = [(x, y, 2.0) for x, y, _ in model.geom_pos[1:]]
  points.extend([(4.99, 0, 2), (5.01, 0, 2)])
  direction = np.array([0.0, 0.0, -1.0])
  expected = [
    mujoco.mj_ray(model, data, np.array(p), direction, None, True, -1, None)
    for p in points
  ]
  boxes = torch.from_numpy(classroom.depth_boxes()).expand(len(points), -1, -1)
  origins = torch.tensor(points, dtype=torch.float32)
  rays = torch.tensor(direction, dtype=torch.float32).expand(len(points), 1, 3)
  distances = cast_rays(origins, rays, boxes, ground_plane=False)[:, 0]
  np.testing.assert_allclose(distances[:-1].numpy(), expected[:-1], atol=1e-6)
  assert expected[-1] == -1 and distances[-1] > 100
  assert cast_rays(origins, rays, boxes)[-1, 0] == 2
