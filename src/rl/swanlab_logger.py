"""SwanLab logging for RSL-RL, with local TensorBoard metrics as a backup."""

import json
import traceback
from dataclasses import asdict, is_dataclass
from pathlib import Path

from rsl_rl.utils.logger import Logger
from torch.utils.tensorboard import SummaryWriter


class SwanLabSummaryWriter(SummaryWriter):
  """Send a complete metric batch per PPO iteration, using its iteration index."""

  def __init__(self, log_dir: str, cfg: dict, env_cfg: object):
    import swanlab

    if is_dataclass(env_cfg):
      env_cfg = asdict(env_cfg)
    config = json.loads(json.dumps(
      {"train_cfg": cfg, "env_cfg": env_cfg}, default=str
    ))
    self.run = swanlab.init(
      project=cfg["swanlab_project"],
      workspace=cfg.get("swanlab_workspace"),
      name=Path(log_dir).name,
      mode=cfg.get("swanlab_mode", "online"),
      tags=list(cfg.get("swanlab_tags", ())),
      log_dir=str(Path(log_dir) / "swanlog"),
      config=config,
    )
    self.pending: dict[str, float] = {}
    try:
      super().__init__(log_dir=log_dir, flush_secs=10)
    except BaseException as error:
      self.run.finish(state="crashed", error=str(error))
      raise

  def add_scalar(self, tag, scalar_value, global_step=None, **kwargs):
    super().add_scalar(tag, scalar_value, global_step, **kwargs)
    # RSL-RL also emits reward curves indexed by elapsed seconds. Keep these
    # in TensorBoard so all SwanLab metrics share one consistent iteration axis.
    if not tag.endswith("/time"):
      self.pending[tag] = float(scalar_value)

  def log_iteration(self, iteration: int):
    if self.pending:
      self.run.log(self.pending, step=iteration)
      self.pending = {}

  def save_file(self, path: str):
    path = Path(path).resolve()
    return self.run.save(str(path), base_path=str(path.parent), policy="now")

  def finish(self, error: BaseException | None = None):
    try:
      if error is None:
        self.run.finish()
      else:
        self.run.finish(
          state="aborted" if isinstance(error, KeyboardInterrupt) else "crashed",
          error="".join(traceback.format_exception(error)),
        )
    finally:
      self.close()


class TrainingLogger(Logger):
  """Reuse reward aggregation and console output; initialize writers on rank 0."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.writer = None
    self.logger_type = self.cfg.get("logger", "swanlab").lower()

  def init_logging_writer(self):
    if self.log_dir is None or self.disable_logs or self.writer is not None:
      return
    if self.logger_type != "swanlab":
      return super().init_logging_writer()
    self.writer = SwanLabSummaryWriter(self.log_dir, self.cfg, self.env_cfg)
    self._store_code_state()

  def log(self, it: int, *args, **kwargs):
    super().log(it, *args, **kwargs)
    if isinstance(self.writer, SwanLabSummaryWriter):
      self.writer.log_iteration(it)

  def save_model(self, path: str, it: int):
    if self.logger_type != "swanlab":
      return super().save_model(path, it)
    if self.cfg.get("upload_model", False) and isinstance(self.writer, SwanLabSummaryWriter):
      self.writer.save_file(path)

  def stop_logging_writer(self, error: BaseException | None = None):
    # Clear before closing: the error handler may also call this method.
    if self.writer is None:
      return
    super().stop_logging_writer()
    writer, self.writer = self.writer, None
    if isinstance(writer, SwanLabSummaryWriter):
      writer.finish(error)
    elif self.logger_type == "tensorboard":
      writer.close()
