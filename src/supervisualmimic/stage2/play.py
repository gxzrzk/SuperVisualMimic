"""Stage 2 browser viewer. The Teacher mode needs no policy weights."""

import argparse
from pathlib import Path

import mujoco as mj
import torch
from tensordict import TensorDict

from supervisualmimic import recipes
from supervisualmimic.models import MultiEncoderAE
from supervisualmimic.representations import PROPRIO_NOISE_HALF_WIDTHS
from supervisualmimic.stage1.play_vision import serve
from supervisualmimic.stage1.playback import Playback, checkpoints
from supervisualmimic.tasks.task_spec import TaskSpec

from .environment import configure
from .patrol import PATROL_DIM
from .scene import HULLS, place
from .teacher import DodgeTeacher


class PatrolPlayback(Playback):
  configure_env = staticmethod(configure)
  teacher_cls = DodgeTeacher

  def __init__(self, seed=42, mode="Vision", *, training_noise=False):
    self.mode = mode
    self.action_noise = self.proprio_noise = training_noise and mode != "Teacher"
    self.action_std = recipes.get("five-view").make_runner_cfg().policy.noise
    self.sensor_bounds = torch.repeat_interleave(
      torch.tensor(list(PROPRIO_NOISE_HALF_WIDTHS.values())),
      torch.tensor([3, 3, 29, 29, 29]),
    )
    self.sensor_rng = torch.Generator()
    self.action_rng = torch.Generator()
    super().__init__(seed)
    self.noisy = training_noise
    self.furniture.update(self.model.geom(h).id for h in HULLS)

  def scene_boxes(self, offset=0):
    return self.teacher.patrol.boxes(offset)

  def move_scene(self, offset):
    place(self.data, self.scene_boxes(offset)[0].numpy())

  def reset(self, repeat=False):
    generator = self.teacher.patrol.generator
    if repeat:
      generator.set_state(self.initial_generator)
    else:
      self.initial_generator = generator.get_state()
    super().reset(repeat)
    self.action_rng.manual_seed(self.scene_seed + 2)

  def proprio(self):
    reading = super().proprio()
    if not self.proprio_noise:
      return reading
    if self.steps == 0:
      self.sensor_rng.manual_seed(self.scene_seed + 1)
    jitter = torch.rand(reading.shape, generator=self.sensor_rng) * 2 - 1
    return reading + jitter * self.sensor_bounds

  def set_policy_noise(self, action_noise, proprio_noise):
    if (action_noise, proprio_noise) == (self.action_noise, self.proprio_noise):
      return
    self.action_noise, self.proprio_noise = action_noise, proprio_noise
    self.stats.clear()
    self.reset(repeat=True)
    self.last_reason = "切换策略噪声"

  def advance_navigation(self):
    if self.mode == "Motion":
      self.teacher.step(
        torch.tensor(self.data.qpos[None], dtype=torch.float32),
        joint_velocity=torch.tensor(self.data.qvel[None, 6:], dtype=torch.float32),
        velocity_xy=torch.tensor(self.data.qvel[None, :2], dtype=torch.float32),
      )
    else:
      self.teacher.patrol.age += 1
      super().advance_navigation()

  def observe(self):
    vision = super().observe()
    if self.mode == "Motion":
      return self.teacher.motion_goal(
        torch.tensor(self.data.qpos[None], dtype=torch.float32)
      )
    return vision

  def _legacy_goal(self, vision):
    p = self.teacher.patrol
    extra = p.routes.observation(
      p.route,
      p.phase,
      torch.tensor(self.data.qpos[None, :7], dtype=torch.float32),
      torch.tensor(self.data.qvel[None, :2], dtype=torch.float32),
    )
    return torch.cat((vision, extra), -1)

  @torch.no_grad()
  def step(self, policy):
    if self.paused:
      return
    if self.mode != "Teacher":

      def execute(goal, history):
        if getattr(policy, "legacy_patrol", False):
          goal = self._legacy_goal(goal)
        mean = policy(goal, history)
        if not self.action_noise:
          return mean
        return (
          mean + torch.randn(mean.shape, generator=self.action_rng) * self.action_std
        )

      return super().step(execute)
    self.observe()
    self.data.qpos[:] = self.teacher.step()[0].numpy()
    self.move_scene(0)
    mj.mj_forward(self.model, self.data)
    self.steps += 1
    self.stats["goals"] += int(self.nav.state.goals_reached[0]) - self.episode_goals
    self.episode_goals = int(self.nav.state.goals_reached[0])
    if self.nav.state.timed_out[0]:
      self.stats["超时"] += 1
      self.reset()


def load_vision(path):
  """Keep old Stage 1, Stage 2 and hybrid snapshots usable in the same viewer."""
  model = torch.jit.load(str(path), map_location="cpu").eval()
  weights = model.state_dict()
  width = weights["encoder.mlp.0.weight"].shape[1]
  features = weights["encoder.fusion.0.weight"].shape[0]
  extra = width - features - 2 - 10 * 93
  if extra not in (0, PATROL_DIM):
    raise ValueError(f"Unsupported Vision input width: {width}")

  def policy(goal, history):
    return model(goal, history)

  policy.legacy_patrol = bool(extra)

  with torch.inference_mode():
    sample = policy(torch.zeros(1, 23042 + extra), torch.zeros(1, 10, 93))
    if sample.shape != (1, 29) or not torch.isfinite(sample).all():
      raise ValueError("Invalid Vision policy output")
  return policy


def load_motion(path):
  cfg = recipes.get("five-view").make_runner_cfg()
  actor = MultiEncoderAE(
    93,
    29,
    [TaskSpec("motion", 670, None)],
    {"motion": 1.0},
    cfg.latent_dim,
    cfg.actor_hidden_dims,
    0.0,
    10,
  ).eval()
  state = torch.load(path.with_name("actor.pt"), map_location="cpu")
  actor.load_state_dict({k: state[k] for k in actor.state_dict()})
  return lambda goal, history: actor(
    TensorDict({"goal_motion": goal, "history": history}, batch_size=[1])
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--mode", choices=["vision", "motion", "teacher"], default="vision"
  )
  parser.add_argument(
    "--hybrid",
    action="store_true",
    help="Start with a mixed encoder/decoder snapshot from logs/hybrid",
  )
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", default=8080, type=int)
  parser.add_argument("--seed", default=42, type=int)
  parser.add_argument("--paused", action="store_true")
  parser.add_argument(
    "--training-noise",
    action="store_true",
    help="Enable training action, proprioceptive and depth noise",
  )
  args = parser.parse_args()
  if args.training_noise and args.mode == "teacher":
    parser.error("Teacher playback does not use a policy")
  if args.hybrid and args.mode == "teacher":
    parser.error("Teacher playback does not use policy weights")
  torch.set_num_threads(3)

  def scan():
    if args.mode == "teacher":
      return {"Teacher": {"参考动作": None}}
    filename = "actor.pt" if args.mode == "motion" else "vision.pt"
    normal = {
      f"{stage} / {run}": models
      for stage, folder in (
        ("Stage 2", "logs/stage2"),
        ("Stage 1", "logs/stage1/joint"),
      )
      for run, models in checkpoints(Path(folder), filename=filename).items()
    }

    mixed = {
      f"Hybrid / {run}": models
      for run, models in checkpoints(Path("logs/hybrid"), filename=filename).items()
    }
    if args.hybrid:
      return (mixed | normal) if mixed else {}
    return normal | mixed

  models = scan()
  if not models:
    parser.error(
      "No hybrid snapshots under logs/hybrid"
      if args.hybrid
      else "No snapshots available"
    )
  path = next(iter(next(iter(models.values())).values()))
  load = {"motion": load_motion, "vision": load_vision, "teacher": lambda _: None}[
    args.mode
  ]
  sim = PatrolPlayback(args.seed, args.mode.title(), training_noise=args.training_noise)
  serve(args, sim, models, load(path), path, scan=scan, load=load)


if __name__ == "__main__":
  main()
