"""Kinematic teacher contracts. No checkpoint or training loop is required."""

import pytest
import torch

from supervisualmimic import paths
from supervisualmimic.teacher import ClassroomTeacher, MatchCfg, MotionDatabase
from supervisualmimic.teacher.controller import align
from supervisualmimic.teacher.database import HORIZON, rotate
from supervisualmimic.terrain.command import heading_of


@pytest.fixture(scope="module")
def db():
  if not list((paths.data_dir() / "dodge_new/train/walk").glob("*.npz")):
    pytest.skip("local G1 motion data required")
  return MotionDatabase()


def test_full_windows_and_joint_order(db):
  assert db.index.isfinite().all()
  assert db.support.any() and not db.support.all()
  assert (db.clip[db.valid] == db.clip[db.valid + HORIZON]).all()
  i = db.valid[::93]
  torch.testing.assert_close(
    db.foot_xy(db.pose[i]), db.points[i, :2, :2], atol=2e-5, rtol=0
  )


def test_alignment_changes_only_planar_transform(db):
  i = db.starts
  roots = db.pose[i, :7].clone()
  roots[:, :2] = torch.tensor([2.0, 1.0])
  roots[:, 3:] = torch.tensor([0.70710678, 0, 0, 0.70710678])
  poses = align(db, i, roots)
  torch.testing.assert_close(poses[:, 0, :2], roots[:, :2])
  torch.testing.assert_close(heading_of(poses[:, 0, 3:7]), heading_of(roots[:, 3:]))
  relative = rotate(poses[:, -1, :2] - roots[:, :2], -heading_of(roots[:, 3:]))
  expected = rotate(db.pose[i + HORIZON, :2] - db.pose[i, :2], -db.yaw[i])
  torch.testing.assert_close(relative, expected)
  torch.testing.assert_close(poses[:, -1, 7:], db.pose[i + HORIZON, 7:])


def test_prediction_detects_desk_and_boundary(db):
  t = ClassroomTeacher(3, db=db)
  xy = torch.tensor([[0.0, -0.4], [5.2, 0.0], [1.6, 1.6]])
  i = torch.full((3, 1), db.idle)
  gaps = t.matcher.clearance(xy, torch.zeros(3), i)
  assert (gaps[:2] < 0).all() and gaps[2] > 0


def test_partial_reset_and_measured_feedback(db):
  t = ClassroomTeacher(4, db=db, cfg=MatchCfg(chunk=2))
  t.reset()
  for _ in range(9):
    t.step()
  a = t.pose.clone()
  t.reset(torch.tensor([1, 3]))
  torch.testing.assert_close(t.pose[::2], a[::2])
  measured = t.plan[t.ids, t.cursor + 1].clone()
  measured[:, 0] += 0.01
  t.step(
    measured,
    velocity_xy=torch.zeros(4, 2),
    joint_velocity=torch.zeros(4, 29),
    support=torch.ones(4, 2, dtype=torch.bool),
  )
  assert t.cursor.tolist() == [0, 1, 0, 1]
  assert t.command.shape == (4, 2)
  goal = t.motion_goal(measured)
  assert goal.shape == (4, 670) and goal.isfinite().all()
  torch.testing.assert_close(goal[:, :29], t.pose[:, 7:])
  assert (goal[:, 580:583].norm(dim=-1) > 0).all()
  assert (t.frame + 45 <= db.ends[t.frame]).all()


def test_replan_continuity_and_timeout(db):
  t = ClassroomTeacher(4, db=db)
  t.reset()
  t.nav.max_steps = 33
  for _ in range(33):
    expected = t.plan[t.ids, t.cursor + 1]
    torch.testing.assert_close(t.step(), expected)
    torch.testing.assert_close(
      t.plan[:, :, 3:7].norm(dim=-1), torch.ones_like(t.plan[:, :, 0])
    )
  held = t.pose
  torch.testing.assert_close(t.step(), held)
  assert not t.command.any()
  assert not t.dq.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_batch():
  if not list((paths.data_dir() / "dodge_new/train/walk").glob("*.npz")):
    pytest.skip("local G1 motion data required")
  t = ClassroomTeacher(2048, device="cuda")
  t.reset()
  for _ in range(10):
    t.step()
  assert t.command.shape == (2048, 2)
  assert t.motion_goal().shape == (2048, 670)
  assert t.pose.is_cuda and t.pose.isfinite().all()


def test_invalid_configuration():
  with pytest.raises(ValueError):
    MatchCfg(interval=16)
  with pytest.raises(ValueError):
    MatchCfg(blend=11)
