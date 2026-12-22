"""Teacher targets in world coordinates, shared by collection and imagination."""

import torch
from mjlab.utils.lab_api.math import quat_box_minus

from supervisualmimic.representations import NUM_GOAL_FRAMES, assemble_anchor_window

GOAL_DIM = NUM_GOAL_FRAMES * (29 * 2 + 3 + 6)
FRAME_DIM = 7 + 29 * 2


def reference_window(teacher):
  """Strided goal frames plus the exact target one control step after the action."""
  rows = teacher.ids[:, None]
  offsets = torch.cat((teacher.offsets, teacher.offsets.new_ones(1)))
  index = teacher.cursor[:, None] + offsets
  return torch.cat((teacher.plan[rows, index], teacher.dq[rows, index]), -1)


def motion_goal(window, root):
  frames = window[:, :-1]
  pos, ori = assemble_anchor_window(
    root[:, :3], root[:, 3:7], frames[:, :, :3], frames[:, :, 3:7]
  )
  return torch.cat((frames[:, :, 7:].flatten(1), pos, ori), -1)


def targets(fk, window, dt):
  now, nxt = window[..., 0, :], window[..., -1, :]
  return fk(
    nxt[..., :3],
    nxt[..., 3:7],
    nxt[..., 7:36],
    (nxt[..., :3] - now[..., :3]) / dt,
    quat_box_minus(
      nxt[..., 3:7].reshape(-1, 4), now[..., 3:7].reshape(-1, 4)
    ).reshape_as(nxt[..., :3])
    / dt,
    nxt[..., 36:],
  )
