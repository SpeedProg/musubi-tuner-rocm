"""Tests for graceful interruption, state persistence, and deterministic mid-epoch resumption."""

import os
from pathlib import Path
import random
import tempfile
import torch
from torch.utils.data import DataLoader, TensorDataset
import pytest
from accelerate import Accelerator

from musubi_tuner.utils import train_utils
from musubi_tuner.training.trainer_base import GracefulInterruptionHandler


def test_save_and_load_resume_info_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        state_dir = Path(tmpdir) / "test_model-step00000250-state"
        
        # Save resume manifest
        train_utils.save_resume_info(
            state_dir=state_dir,
            global_step=250,
            epoch=1,
            completed_batches_in_epoch=50,
        )
        
        manifest_file = state_dir / train_utils.RESUME_INFO_FILE
        assert manifest_file.exists()
        
        # Load resume info
        step, epoch, completed_batches = train_utils.load_resume_info(state_dir)
        assert step == 250
        assert epoch == 1
        assert completed_batches == 50


def test_load_resume_info_fallback_regex():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Step-based folder
        step_dir = Path(tmpdir) / "training-run-step00000450-state"
        step_dir.mkdir()
        step, epoch, batches = train_utils.load_resume_info(step_dir)
        assert step == 450
        assert epoch is None
        assert batches is None

        # Epoch-based folder
        epoch_dir = Path(tmpdir) / "training-run-000005-state"
        epoch_dir.mkdir()
        step, epoch, batches = train_utils.load_resume_info(epoch_dir, num_update_steps_per_epoch=200)
        assert step == 1000
        assert epoch == 5
        assert batches == 0


def test_interruption_handler_sentinels():
    with tempfile.TemporaryDirectory() as tmpdir:
        handler = GracefulInterruptionHandler(output_dir=tmpdir)
        assert not handler.is_stop_requested()

        # Create sentinel file in output_dir
        sentinel = Path(tmpdir) / ".stop_training"
        sentinel.touch()

        # Handler should detect sentinel and clean it up
        assert handler.is_stop_requested()
        assert not sentinel.exists()


def test_dataloader_deterministic_skip():
    accelerator = Accelerator()
    
    # Create synthetic dataset with 20 items: [0, 1, ..., 19]
    data = torch.arange(20)
    dataset = TensorDataset(data)
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
    dataloader = accelerator.prepare(dataloader)
    
    # Full pass yields 10 batches: [0, 1], [2, 3], ..., [18, 19]
    full_batches = [batch[0].tolist() for batch in dataloader]
    assert len(full_batches) == 10
    assert full_batches[0] == [0, 1]
    assert full_batches[3] == [6, 7]
    assert full_batches[9] == [18, 19]

    # Resume at step 3 (skip first 3 batches)
    skipped_dataloader = accelerator.skip_first_batches(dataloader, num_batches=3)
    resumed_batches = [batch[0].tolist() for batch in skipped_dataloader]
    
    # Should have remaining 7 batches starting from batch index 3 ([6, 7])
    assert len(resumed_batches) == 7
    assert resumed_batches == full_batches[3:]
    assert resumed_batches[0] == [6, 7]
    assert resumed_batches[-1] == [18, 19]
