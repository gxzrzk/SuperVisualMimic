"""What a task's sensors read of the robot.

A sensor reports late, and over an episode it stays the same imperfect sensor.
``SensorFeed`` keeps both for each batch row: the robot's last few states, of
which the sensor sees one some control steps old, and a noise vector drawn when
the row's episode begins.
"""

from __future__ import annotations

import torch


class SensorFeed:
  """The states a lagging sensor reads, for one consumer of a sensed goal.

  ``lag`` is the inclusive range of control steps by which the sensor's view of
  the robot is late, drawn per row at every reading. ``noise_dim`` numbers per
  row, uniform in (-1, 1), stay fixed over the row's episode.
  """

  def __init__(
    self, lag: tuple[int, int], noise_dim: int, frame_offsets: tuple[int, ...] = (0,)
  ) -> None:
    if not 0 <= lag[0] <= lag[1]:
      raise ValueError(f"a lag range runs from a low to a high step count: {lag}")
    self._lag = lag
    self._offsets = frame_offsets
    self._noise_dim = noise_dim
    # The last ``max_lag + 1`` states of every row, newest last.
    self._aux: torch.Tensor | None = None
    self._joints: torch.Tensor | None = None
    self._noise: torch.Tensor | None = None

  @property
  def max_lag(self) -> int:
    return self._lag[1] + self._offsets[-1]

  def state_at_lag(self, lag: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Read a fixed timestamp without resampling the sensor delay."""
    if self._aux is None or self._joints is None:
      raise RuntimeError("the feed has taken in no state yet")
    if not 0 <= lag <= self.max_lag:
      raise ValueError("timestamp outside sensor history")
    index = self.max_lag - lag
    return self._aux[:, index], self._joints[:, index]

  def clear(self) -> None:
    """Forget every row: the next state taken in begins all episodes."""
    self._aux = self._joints = self._noise = None

  def begin(self, aux_state: torch.Tensor, joint_pos: torch.Tensor) -> None:
    """Begin every row's episode at the newest of ``aux_state`` (B, T, 7) and
    ``joint_pos`` (B, T, J), the T states that led up to it, oldest first."""
    keep = self.max_lag + 1
    if aux_state.shape[1] < keep:
      raise ValueError(
        f"a lag of {self.max_lag} steps needs {keep} states, got {aux_state.shape[1]}"
      )
    self._aux = aux_state[:, -keep:].detach()
    self._joints = joint_pos[:, -keep:].detach()
    self._noise = self._draw_noise(aux_state.shape[0], aux_state.device)

  def advance(
    self,
    aux_state: torch.Tensor,
    joint_pos: torch.Tensor,
    restarted: torch.Tensor | None = None,
  ) -> None:
    """Take in the next state, ``aux_state`` (B, 7) and ``joint_pos`` (B, J).
    Rows in ``restarted`` (B,) begin a new episode with it: it is all their
    past, and they draw new noise."""
    aux_state, joint_pos = aux_state.detach(), joint_pos.detach()
    if self._aux is None or self._joints is None or self._noise is None:
      repeat = self.max_lag + 1
      self.begin(
        aux_state.unsqueeze(1).repeat(1, repeat, 1),
        joint_pos.unsqueeze(1).repeat(1, repeat, 1),
      )
      return
    aux = torch.cat([self._aux[:, 1:], aux_state.unsqueeze(1)], dim=1)
    joints = torch.cat([self._joints[:, 1:], joint_pos.unsqueeze(1)], dim=1)
    if restarted is not None:
      fresh = restarted.bool()
      aux = torch.where(fresh.view(-1, 1, 1), aux_state.unsqueeze(1), aux)
      joints = torch.where(fresh.view(-1, 1, 1), joint_pos.unsqueeze(1), joints)
      redrawn = self._draw_noise(aux_state.shape[0], aux_state.device)
      self._noise = torch.where(fresh.view(-1, 1), redrawn, self._noise)
    self._aux, self._joints = aux, joints

  def read(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """What the sensor sees now: the root pose (B, 7) and joint positions (B, J)
    with an extra time axis for multiple offsets, and the episode's noise (B, noise_dim)."""
    lag, noise = self.sample_lags()
    rows = torch.arange(len(lag), device=lag.device)
    if lag.ndim == 2:
      rows = rows[:, None]
    index = self.max_lag - lag
    return self._aux[rows, index], self._joints[rows, index], noise

  def sample_lags(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the same timestamps for cached images and direct state reads."""
    if self._aux is None or self._joints is None or self._noise is None:
      raise RuntimeError("the feed has taken in no state yet")
    low, high = self._lag
    lag = torch.randint(low, high + 1, (len(self._aux),), device=self._aux.device)
    # One lag sample for the entire stack, keeping temporal spacing exact.
    if len(self._offsets) > 1:
      lag = torch.stack([lag + offset for offset in self._offsets], dim=1)
    self.last_lags = lag
    return lag, self._noise

  def _draw_noise(self, rows: int, device: torch.device) -> torch.Tensor:
    return torch.rand(rows, self._noise_dim, device=device) * 2.0 - 1.0
