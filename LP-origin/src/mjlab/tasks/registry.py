"""Task registry system for managing environment registration and creation.
任务注册表系统：用于强化学习环境任务的统一注册、查询与深拷贝实例化。

核心职责：
1. 维护全局任务配置字典 (`task_id` -> `_TaskCfg`)。
2. 区分训练环境配置 (`env_cfg`) 与回放/推理环境配置 (`play_env_cfg`)，确保回放时保留与训练一致的观测噪声破坏 (Observation Corruption) 设定。
3. 绑定算法训练器配置 (`rl_cfg`) 与自定义 Runner 类 (例如 `RunnerRaycast`)。
4. 返回配置的完整深拷贝 (`deepcopy`)，避免并行或多次实验中发生配置污染。
"""

from copy import deepcopy
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.rl import RslRlBaseRunnerCfg


@dataclass
class _TaskCfg:
  """Internal task registration entry storing environment and RL configurations.
  内部任务注册项：存储训练/回放环境配置、强化学习算法配置及专属 Runner 类型。
  """
  env_cfg: ManagerBasedRlEnvCfg
  play_env_cfg: ManagerBasedRlEnvCfg
  rl_cfg: RslRlBaseRunnerCfg
  runner_cls: type | None


# Private module-level registry: task_id -> task config.
# 模块级私有任务注册表：task_id 字符串映射至任务配置实体。
_REGISTRY: dict[str, _TaskCfg] = {}


def _preserve_actor_corruption_for_play(
  env_cfg: ManagerBasedRlEnvCfg,
  play_env_cfg: ManagerBasedRlEnvCfg,
) -> None:
  """Keep play actor inputs on the same corruption setting as training.
  使回放环境中的 Actor 观测项保持与训练阶段完全一致的噪声破坏开关。

  Args:
    env_cfg: Training environment configuration.
      训练阶段环境配置。
    play_env_cfg: Play/evaluation environment configuration.
      回放/评估阶段环境配置。
  """
  train_actor = env_cfg.observations.get("actor") if env_cfg.observations else None
  play_actor = (
    play_env_cfg.observations.get("actor") if play_env_cfg.observations else None
  )
  if train_actor is None or play_actor is None:
    return

  play_actor.enable_corruption = train_actor.enable_corruption


def register_mjlab_task(
  task_id: str,
  env_cfg: ManagerBasedRlEnvCfg,
  play_env_cfg: ManagerBasedRlEnvCfg,
  rl_cfg: RslRlBaseRunnerCfg,
  runner_cls: type | None = None,
) -> None:
  """Register an environment task into the global registry.
  向全局注册表中注册强化学习仿真环境任务。

  Args:
    task_id: Unique task identifier (e.g., "Mjlab-CircularGoal-Flat-G1Rw-Pure-v6").
      任务全局唯一标识符 (例如 "Mjlab-CircularGoal-Flat-G1Rw-Pure-v6")。
    env_cfg: Environment configuration used for training.
      用于策略网络训练的环境配置对象。
    play_env_cfg: Environment configuration in "play" mode (e.g., fewer envs, no domain rand).
      用于测试回放或推理的环境配置对象 (通常关闭部分域随机化、缩减环境并行数)。
    rl_cfg: RL runner configuration (PPO hyperparams, network architecture, etc.).
      强化学习 Runner 算法超参数配置对象 (PPO 学习率、梯度截断、策略网络结构等)。
    runner_cls: Optional custom runner class. If None, uses OnPolicyRunner.
      可选的自定义算法运行器类。若为 None 则默认采用通用 OnPolicyRunner。
  """
  if task_id in _REGISTRY:
    raise ValueError(f"Task '{task_id}' is already registered")
  _preserve_actor_corruption_for_play(env_cfg, play_env_cfg)
  _REGISTRY[task_id] = _TaskCfg(env_cfg, play_env_cfg, rl_cfg, runner_cls)


def list_tasks() -> list[str]:
  """List all registered task IDs.
  列出全局注册表中所有已注册的任务 ID 列表 (按字母序升序排序)。

  Returns:
    Sorted list of registered task ID strings.
    排序后的任务标识符列表。
  """
  return sorted(_REGISTRY.keys())


def load_env_cfg(task_name: str, play: bool = False) -> ManagerBasedRlEnvCfg:
  """Load environment configuration for a task.
  加载指定任务的环境配置对象。

  Returns a deep copy to prevent mutation of the registered config.
  返回配置对象的独立深拷贝 (deepcopy)，防止调用方就地修改导致配置污染。

  Args:
    task_name: Registered task identifier.
      已注册的任务名称。
    play: Whether to return the play-mode environment configuration.
      是否返回回放/评估模式的环境配置对象。

  Returns:
    A deep copy of ManagerBasedRlEnvCfg.
    环境配置对象的独立深拷贝。
  """
  return deepcopy(
    _REGISTRY[task_name].env_cfg if not play else _REGISTRY[task_name].play_env_cfg
  )


def load_rl_cfg(task_name: str) -> RslRlBaseRunnerCfg:
  """Load RL configuration for a task.
  加载指定任务的强化学习算法超参数配置对象。

  Returns a deep copy to prevent mutation of the registered config.
  返回配置对象的独立深拷贝以防污染。

  Args:
    task_name: Registered task identifier.
      已注册的任务名称。

  Returns:
    A deep copy of RslRlBaseRunnerCfg.
    强化学习超参数配置对象的独立深拷贝。
  """
  return deepcopy(_REGISTRY[task_name].rl_cfg)


def load_runner_cls(task_name: str) -> type | None:
  """Load the runner class for a task.
  获取指定任务绑定的算法运行器类。

  If None, the default OnPolicyRunner will be used.
  若返回 None 则默认采用 MjlabOnPolicyRunner。

  Args:
    task_name: Registered task identifier.
      已注册的任务名称。

  Returns:
    Runner class or None.
    Runner 类定义或 None。
  """
  return _REGISTRY[task_name].runner_cls
