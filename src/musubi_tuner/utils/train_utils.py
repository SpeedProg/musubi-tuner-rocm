import argparse
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Callable, Optional, Tuple

import accelerate
import torch

from musubi_tuner.utils import huggingface_utils
from musubi_tuner.utils.model_utils import str_to_dtype

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# checkpointファイル名
EPOCH_STATE_NAME = "{}-{:06d}-state"
EPOCH_FILE_NAME = "{}-{:06d}"
EPOCH_DIFFUSERS_DIR_NAME = "{}-{:06d}"
LAST_STATE_NAME = "{}-state"
STEP_STATE_NAME = "{}-step{:08d}-state"
STEP_FILE_NAME = "{}-step{:08d}"
STEP_DIFFUSERS_DIR_NAME = "{}-step{:08d}"
RESUME_INFO_FILE = "training_resume_info.json"


def save_resume_info(
    state_dir: str | Path,
    global_step: int,
    epoch: int,
    completed_batches_in_epoch: int,
) -> None:
    """Save metadata json file inside checkpoint state directory for deterministic resume.

    Args:
        state_dir: Target state directory.
        global_step: Total optimization steps completed.
        epoch: Current epoch index (0-indexed).
        completed_batches_in_epoch: Number of DataLoader batches consumed in current epoch.
    """
    target_dir = Path(state_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / RESUME_INFO_FILE
    data = {
        "global_step": int(global_step),
        "epoch": int(epoch),
        "completed_batches_in_epoch": int(completed_batches_in_epoch),
        "saved_at": time.time(),
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved resume info to {manifest_path}: step={global_step}, epoch={epoch}, batches={completed_batches_in_epoch}")


def load_resume_info(
    resume_path: str | Path,
    num_update_steps_per_epoch: Optional[int] = None,
) -> Tuple[int, Optional[int], Optional[int]]:
    """Load resume step, epoch, and completed batches from state directory or folder name.

    Args:
        resume_path: Path to state directory.
        num_update_steps_per_epoch: Optional update steps per epoch to infer step from epoch.

    Returns:
        Tuple of (global_step, epoch, completed_batches_in_epoch).
    """
    target_dir = Path(resume_path)
    manifest_path = target_dir / RESUME_INFO_FILE

    if manifest_path.exists():
        try:
            with manifest_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            global_step = int(data.get("global_step", 0))
            epoch = int(data.get("epoch", 0)) if "epoch" in data else None
            completed_batches = int(data.get("completed_batches_in_epoch", 0)) if "completed_batches_in_epoch" in data else None
            logger.info(
                f"Loaded resume info from manifest: step={global_step}, epoch={epoch}, completed_batches={completed_batches}"
            )
            return global_step, epoch, completed_batches
        except Exception as e:
            logger.warning(f"Failed to parse {manifest_path}: {e}. Falling back to folder name parsing.")

    dir_name = target_dir.name
    # 1. Match step-state pattern (e.g. *-step00000250-state or step-250)
    step_match = re.search(r"step-?(\d+)", dir_name, re.IGNORECASE)
    if step_match:
        step_no = int(step_match.group(1))
        logger.info(f"Extracted step={step_no} from resume directory name '{dir_name}'")
        return step_no, None, None

    # 2. Match epoch-state pattern (e.g. *-000004-state or epoch-4-state)
    epoch_match = re.search(r"(?:epoch-?|(?<=-))(\d{2,6})-state", dir_name, re.IGNORECASE)
    if epoch_match:
        epoch_no = int(epoch_match.group(1))
        if num_update_steps_per_epoch is not None and num_update_steps_per_epoch > 0:
            step_no = epoch_no * num_update_steps_per_epoch
            logger.info(f"Extracted epoch={epoch_no} (step={step_no}) from resume directory name '{dir_name}'")
            return step_no, epoch_no, 0
        logger.info(f"Extracted epoch={epoch_no} from resume directory name '{dir_name}'")
        return 0, epoch_no, 0

    logger.warning(f"Could not parse step/epoch from resume path '{resume_path}'. Defaulting to step 0.")
    return 0, None, None


def get_sanitized_config_or_none(args: argparse.Namespace):
    # if `--log_config` is enabled, return args for logging. if not, return None.
    # when `--log_config is enabled, filter out sensitive values from args
    # if wandb is not enabled, the log is not exposed to the public, but it is fine to filter out sensitive values to be safe

    if not args.log_config:
        return None

    sensitive_args = ["wandb_api_key", "huggingface_token"]
    sensitive_path_args = [
        "dit",
        "vae",
        "text_encoder1",
        "text_encoder2",
        "image_encoder",
        "base_weights",
        "network_weights",
        "output_dir",
        "logging_dir",
    ]
    filtered_args = {}
    for k, v in vars(args).items():
        # filter out sensitive values and convert to string if necessary
        if k not in sensitive_args + sensitive_path_args:
            # Accelerate values need to have type `bool`,`str`, `float`, `int`, or `None`.
            if v is None or isinstance(v, bool) or isinstance(v, str) or isinstance(v, float) or isinstance(v, int):
                filtered_args[k] = v
            # accelerate does not support lists
            elif isinstance(v, list):
                filtered_args[k] = f"{v}"
            # accelerate does not support objects
            elif isinstance(v, object):
                filtered_args[k] = f"{v}"

    return filtered_args


def reset_progress_bar_timing(progress_bar) -> None:
    """Exclude the first completed step from tqdm rate and ETA calculations."""
    if progress_bar.disable:
        return

    completed = progress_bar.n
    progress_bar.reset()  # public API: resets start_t/last_print_t and the EMAs, but also zeroes n
    progress_bar.initial = completed
    progress_bar.n = completed
    progress_bar.last_print_n = completed
    progress_bar.refresh()


class LossRecorder:
    def __init__(self):
        self.loss_list: list[float] = []
        self.loss_total: float = 0.0

    def add(self, *, epoch: int, step: int, loss: float) -> None:
        if epoch == 0:
            self.loss_list.append(loss)
        else:
            while len(self.loss_list) <= step:
                self.loss_list.append(0.0)
            self.loss_total -= self.loss_list[step]
            self.loss_list[step] = loss
        self.loss_total += loss

    @property
    def moving_average(self) -> float:
        return self.loss_total / len(self.loss_list) if self.loss_list else 0.0


def get_epoch_ckpt_name(model_name, epoch_no: int):
    return EPOCH_FILE_NAME.format(model_name, epoch_no) + ".safetensors"


def get_step_ckpt_name(model_name, step_no: int):
    return STEP_FILE_NAME.format(model_name, step_no) + ".safetensors"


def get_last_ckpt_name(model_name):
    return model_name + ".safetensors"


def get_remove_epoch_no(args: argparse.Namespace, epoch_no: int):
    if args.save_last_n_epochs is None:
        return None

    remove_epoch_no = epoch_no - args.save_every_n_epochs * args.save_last_n_epochs
    if remove_epoch_no < 0:
        return None
    return remove_epoch_no


def get_remove_step_no(args: argparse.Namespace, step_no: int):
    if args.save_last_n_steps is None:
        return None

    # calculate the step number to remove from the last_n_steps and save_every_n_steps
    # e.g. if save_every_n_steps=10, save_last_n_steps=30, at step 50, keep 30 steps and remove step 10
    remove_step_no = step_no - args.save_last_n_steps - 1
    remove_step_no = remove_step_no - (remove_step_no % args.save_every_n_steps)
    if remove_step_no < 0:
        return None
    return remove_step_no


def save_and_remove_state_on_epoch_end(
    args: argparse.Namespace,
    accelerator: accelerate.Accelerator,
    epoch_no: int,
    global_step: Optional[int] = None,
    completed_batches_in_epoch: Optional[int] = None,
):
    model_name = args.output_name

    logger.info("")
    logger.info(f"saving state at epoch {epoch_no}")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(args.output_dir, EPOCH_STATE_NAME.format(model_name, epoch_no))
    accelerator.save_state(state_dir)
    if global_step is not None:
        save_resume_info(
            state_dir,
            global_step=global_step,
            epoch=epoch_no,
            completed_batches_in_epoch=completed_batches_in_epoch if completed_batches_in_epoch is not None else 0,
        )

    if args.save_state_to_huggingface:
        logger.info("uploading state to huggingface.")
        huggingface_utils.upload(args, state_dir, "/" + EPOCH_STATE_NAME.format(model_name, epoch_no))

    last_n_epochs = args.save_last_n_epochs_state if args.save_last_n_epochs_state else args.save_last_n_epochs
    if last_n_epochs is not None:
        remove_epoch_no = epoch_no - args.save_every_n_epochs * last_n_epochs
        state_dir_old = os.path.join(args.output_dir, EPOCH_STATE_NAME.format(model_name, remove_epoch_no))
        if os.path.exists(state_dir_old):
            logger.info(f"removing old state: {state_dir_old}")
            shutil.rmtree(state_dir_old)


def save_and_remove_state_stepwise(
    args: argparse.Namespace,
    accelerator: accelerate.Accelerator,
    step_no: int,
    epoch: Optional[int] = None,
    completed_batches_in_epoch: Optional[int] = None,
):
    model_name = args.output_name

    logger.info("")
    logger.info(f"saving state at step {step_no}")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(args.output_dir, STEP_STATE_NAME.format(model_name, step_no))
    accelerator.save_state(state_dir)
    save_resume_info(
        state_dir,
        global_step=step_no,
        epoch=epoch if epoch is not None else 0,
        completed_batches_in_epoch=completed_batches_in_epoch if completed_batches_in_epoch is not None else 0,
    )

    if args.save_state_to_huggingface:
        logger.info("uploading state to huggingface.")
        huggingface_utils.upload(args, state_dir, "/" + STEP_STATE_NAME.format(model_name, step_no))

    last_n_steps = args.save_last_n_steps_state if args.save_last_n_steps_state else args.save_last_n_steps
    if last_n_steps is not None:
        # last_n_steps前のstep_noから、save_every_n_stepsの倍数のstep_noを計算して削除する
        remove_step_no = step_no - last_n_steps - 1
        remove_step_no = remove_step_no - (remove_step_no % args.save_every_n_steps)

        if remove_step_no > 0:
            state_dir_old = os.path.join(args.output_dir, STEP_STATE_NAME.format(model_name, remove_step_no))
            if os.path.exists(state_dir_old):
                logger.info(f"removing old state: {state_dir_old}")
                shutil.rmtree(state_dir_old)


def save_state_on_train_end(
    args: argparse.Namespace,
    accelerator: accelerate.Accelerator,
    global_step: Optional[int] = None,
    epoch: Optional[int] = None,
    completed_batches_in_epoch: Optional[int] = None,
):
    model_name = args.output_name

    logger.info("")
    logger.info("saving last state.")
    os.makedirs(args.output_dir, exist_ok=True)

    state_dir = os.path.join(args.output_dir, LAST_STATE_NAME.format(model_name))
    accelerator.save_state(state_dir)
    if global_step is not None:
        save_resume_info(
            state_dir,
            global_step=global_step,
            epoch=epoch if epoch is not None else 0,
            completed_batches_in_epoch=completed_batches_in_epoch if completed_batches_in_epoch is not None else 0,
        )

    if args.save_state_to_huggingface:
        logger.info("uploading last state to huggingface.")
        huggingface_utils.upload(args, state_dir, "/" + LAST_STATE_NAME.format(model_name))


def get_lin_function(x1: float = 256, y1: float = 0.5, x2: float = 4096, y2: float = 1.15) -> Callable[[float], float]:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return lambda x: m * x + b


def resolve_save_dtype(save_precision: str | None, full_fp16: bool = False, full_bf16: bool = False) -> torch.dtype:
    """Resolve the dtype for saving network weights.

    Explicit --save_precision wins; otherwise follow full_fp16/full_bf16 so the
    saved weights match the training precision; otherwise fp32, the precision
    the network weights are actually trained in.
    """
    if save_precision is not None:
        return str_to_dtype(save_precision)
    if full_fp16:
        return torch.float16
    if full_bf16:
        return torch.bfloat16
    return torch.float32
