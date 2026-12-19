import torch

from supervisualmimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supervisualmimic.tasks.classroom_rewards import (
  Ball,
  ClassroomStep,
  Patrol,
  classroom_rewards,
  configure_classroom_rewards,
  root_distance,
)
from supervisualmimic.terrain.classroom import terrain_boxes
from tests.conftest import (
  make_mock_buffer,
  make_mock_command_env,
  make_mock_dynamics,
  make_mock_wm_representation,
)


def test_root_distance_dynamic_only():
  root = torch.zeros(4, 3)
  root[:, 2] = 1
  patrol = Patrol(
    torch.tensor([[0.2, 1.0], [3.0, 2.0], [0.4, 0.2], [0.0, 1.0]]),
    torch.tensor([[False, False], [True, False], [True, True], [True, False]]),
  )
  ball = Ball(
    torch.tensor(
      [[float("nan")] * 3, [0.0, 0.0, 4.0], [0.0, 0.0, 0.0], [2.0, 0.0, 1.0]]
    ),
    torch.zeros_like(root),
    torch.ones(4),
    torch.tensor([False, True, False, True]),
  )
  expected = -torch.expm1(-0.3 * torch.tensor([0.0, 1.5, 0.2, 0.0]))
  expected -= torch.expm1(-0.3 * torch.tensor([0.0, 3.0, 0.0, 2.0]))
  torch.testing.assert_close(root_distance(root, patrol, ball), expected)
  assert not root_distance(root, None, None).any()


def inputs(env, positions):
  zeros = positions.new_zeros(len(positions))
  boxes = torch.from_numpy(terrain_boxes()[:, 0]).expand(len(positions), -1, -1)
  return ClassroomStep(
    boxes, torch.tensor([0.1]), zeros + 1, zeros, zeros, zeros.bool()
  )


def test_furniture_only_affects_wall_and_contact():
  pos = torch.tensor([[[0.0, -0.4, 0.8]], [[1.6, 1.6, 0.8]]], requires_grad=True)
  vel = torch.zeros_like(pos)
  rotation = torch.eye(3).expand(2, 1, 3, 3)
  step = inputs(None, pos)
  terms = classroom_rewards(step, pos, rotation, vel, vel, 0.02)
  assert terms.wall_cbf[0] > terms.wall_cbf[1] == 0
  assert not terms.root_distance.any()
  assert terms.collision.tolist() == [True, False]
  terms.total().sum().backward()
  assert torch.isfinite(pos.grad).all()


def test_simulation_and_world_model_share_rewards():
  wrapper = make_mock_command_env()
  wrapper.cfg.rewards = {}
  env = wrapper.unwrapped
  env.step_dt = 0.02
  env.scene.env_origins = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
  motion = env.command_manager.get_term("motion")
  pos = torch.tensor([[[0.0, -0.4, 0.8]], [[1.6, 1.6, 0.8]]])
  motion.robot_body_pos_w = pos + env.scene.env_origins[:, None]
  motion.robot_body_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(2, 1, 4)
  vel = torch.zeros_like(pos)
  motion.robot_body_lin_vel_w = motion.robot_body_ang_vel_w = vel
  env.termination_manager.get_term.return_value = torch.tensor([True, False])
  configure_classroom_rewards(
    wrapper.cfg,
    inputs=inputs,
    imagined_inputs=inputs,
    contacts=lambda env: torch.tensor([True, False]),
  )
  term = wrapper.cfg.rewards["classroom"]
  real = term.func(env, **term.params) * env.step_dt
  rep = make_mock_wm_representation(2)
  rep.world_frame_bodies.return_value = (pos, torch.eye(3).expand(2, 1, 3, 3), vel, vel)
  wm = MultiTaskWorldModelEnv(
    make_mock_dynamics(), rep, wrapper, 2, make_mock_buffer(), [], 1, 0.02
  )
  wm._ref_body_state = motion.motion.body_state(torch.zeros(2, dtype=torch.long))
  wm.terrain_feat = None
  wm._compute_term_prob = lambda *args: torch.full((2,), 0.1)
  action = torch.zeros(2, 29)
  *_, done, imagined = wm._wm_step(
    torch.zeros(2, 214), torch.zeros(2, 7), action, action, torch.zeros(2, 1)
  )
  torch.testing.assert_close(imagined, real)
  torch.testing.assert_close(done, torch.tensor([1.0, 0.1]))
  assert real[0] < -4


def test_mixed_dynamic_batch_has_independent_masks():
  pos = torch.tensor([1.6, 1.6, 0.8]).repeat(3, 1, 1).requires_grad_()
  vel = torch.zeros_like(pos)
  rotation = torch.eye(3).expand(3, 1, 3, 3)
  ball = Ball(
    torch.tensor([[float("nan")] * 3, [2.6, 1.6, 0.8], [2.6, 1.6, 0.8]]),
    torch.tensor([[float("nan")] * 3, [-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
    torch.tensor([float("nan"), 0.1, 0.1]),
    torch.tensor([False, True, True]),
  )
  patrol = Patrol(torch.ones(3, 1), torch.tensor([[True], [False], [True]]))
  step = inputs(None, pos)._replace(ball=ball, patrol=patrol)
  terms = classroom_rewards(step, pos, rotation, vel, vel, 0.02)
  assert not terms.collision.any()
  assert terms.ball_cbf[0] == terms.ball_cbf[2] == 0
  assert terms.ball_cbf[1] > 0
  torch.testing.assert_close(
    terms.root_distance,
    -torch.expm1(torch.tensor(-0.3)) * torch.tensor([1.0, 1.0, 2.0]),
  )
  terms.total().sum().backward()
  assert torch.isfinite(pos.grad).all()
