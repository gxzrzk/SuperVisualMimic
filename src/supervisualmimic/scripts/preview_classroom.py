"""Export the classroom XML and optionally inspect it in the MuJoCo viewer."""

import argparse
from pathlib import Path

from supervisualmimic.paths import data_dir
from supervisualmimic.terrain.classroom import FURNITURE, build_spec


def export_xml(path: Path) -> None:
  spec = build_spec()
  spec.compile()
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(spec.to_xml(), encoding="utf-8")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--output", type=Path, default=data_dir() / "classroom/classroom.xml"
  )
  parser.add_argument("--view", choices=("overview", "top"))
  args = parser.parse_args()
  export_xml(args.output)
  print(f"Exported {len(FURNITURE)} obstacles and floor to {args.output}")
  if args.view:
    import mujoco
    from mujoco import viewer

    model = mujoco.MjModel.from_xml_path(str(args.output))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for box in FURNITURE:
      print(box.name, tuple(round(v, 3) for v in box.center))
    with viewer.launch_passive(model, data) as window:
      import time

      with window.lock():
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = model.camera(args.view).id
        window.opt.label = mujoco.mjtLabel.mjLABEL_GEOM
      while window.is_running():
        window.sync()
        time.sleep(1 / 30)


if __name__ == "__main__":
  main()
