from dataclasses import dataclass, replace

import torch
from mjlab.sensor import ContactMatch, ContactSensor, ContactSensorCfg


@dataclass
class FurnitureContactCfg(ContactSensorCfg):
  control_substeps: int = 4
  furniture_geoms: tuple[str, ...] = ()

  def build(self):
    return FurnitureContactSensor(self)


class FurnitureContactSensor(ContactSensor):
  """One sensor over all desk/chair pairs; ignore floor/self contacts.

  Record found AND nonpositive signed distance at each physics substep. Ordinary
  dist history uses zero for absent contacts, so it cannot safely detect contact
  by distance alone. Explicit bool history also captures zero-force touching.
  """

  def edit_spec(self, scene_spec, entities):
    # Scene.spec_fn adds classroom geoms AFTER sensor specs. Register names from
    # the same layout configuration; MuJoCo resolves and validates them at compile.
    furniture = self.cfg.furniture_geoms
    if not furniture:
      raise ValueError("Stage 1 requires classroom furniture collision geoms")
    original, slots = self.cfg, []
    try:
      for name in furniture:
        self.cfg = replace(
          original,
          name=f"{original.name}_{name}",
          secondary=ContactMatch(mode="geom", pattern=name),
        )
        super().edit_spec(scene_spec, entities)
        slots.extend(self._slots)
    finally:
      self.cfg = original
    self._slots = slots

  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self.failure_history = torch.zeros(
      data.time.shape[0], self.cfg.control_substeps, device=device, dtype=torch.bool
    )

  def update(self, dt):
    super().update(dt)
    contact = self._extract_sensor_data()
    self.failure_history = self.failure_history.roll(1, dims=1)
    self.failure_history[:, 0] = ((contact.found > 0) & (contact.dist <= 0)).any(-1)

  def reset(self, env_ids=None):
    super().reset(env_ids)
    self.failure_history[slice(None) if env_ids is None else env_ids] = False


def wall_hit(env, sensor_name="furniture_contact"):
  """Contact with classroom desks/chairs; floor and self-contact are excluded."""
  return env.scene[sensor_name].failure_history.any(-1)
