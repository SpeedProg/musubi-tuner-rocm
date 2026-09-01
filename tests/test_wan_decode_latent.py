import argparse
from unittest.mock import MagicMock, patch
import torch

from musubi_tuner.wan_generate_video import decode_latent, save_output


def test_decode_latent_reuses_passed_vae():
    """Happy path: decode_latent reuses the provided VAE instance and does not call load_vae."""
    fake_args = argparse.Namespace(
        device="cpu",
        vae_dtype="bfloat16",
        trim_tail_frames=0,
    )
    fake_cfg = MagicMock()
    fake_vae = MagicMock()
    fake_vae.decode.return_value = torch.zeros(1, 3, 5, 16, 16)

    dummy_latent = torch.randn(1, 16, 5, 2, 2)

    with patch("musubi_tuner.wan_generate_video.load_vae") as mock_load_vae:
        result = decode_latent(dummy_latent, fake_args, fake_cfg, vae=fake_vae)

        mock_load_vae.assert_not_called()
        fake_vae.to_device.assert_called_once()
        fake_vae.decode.assert_called_once()
        assert isinstance(result, torch.Tensor)
        assert result.shape == (3, 5, 16, 16)


def test_decode_latent_reuses_args_vae_fallback():
    """Edge case: decode_latent falls back to args._vae when vae argument is None."""
    cached_vae = MagicMock()
    cached_vae.decode.return_value = torch.zeros(1, 3, 5, 16, 16)

    fake_args = argparse.Namespace(
        device="cpu",
        vae_dtype="bfloat16",
        trim_tail_frames=0,
        _vae=cached_vae,
    )
    fake_cfg = MagicMock()
    dummy_latent = torch.randn(1, 16, 5, 2, 2)

    with patch("musubi_tuner.wan_generate_video.load_vae") as mock_load_vae:
        result = decode_latent(dummy_latent, fake_args, fake_cfg, vae=None)

        mock_load_vae.assert_not_called()
        cached_vae.to_device.assert_called_once()
        cached_vae.decode.assert_called_once()
        assert result.shape == (3, 5, 16, 16)


def test_decode_latent_loads_vae_when_none_provided():
    """Edge case: decode_latent loads VAE once when neither argument nor args._vae is available."""
    fresh_vae = MagicMock()
    fresh_vae.decode.return_value = torch.zeros(1, 3, 5, 16, 16)

    fake_args = argparse.Namespace(
        device="cpu",
        vae_dtype="bfloat16",
        trim_tail_frames=0,
    )
    fake_cfg = MagicMock()
    dummy_latent = torch.randn(1, 16, 5, 2, 2)

    with patch("musubi_tuner.wan_generate_video.load_vae", return_value=fresh_vae) as mock_load_vae:
        result = decode_latent(dummy_latent, fake_args, fake_cfg, vae=None)

        mock_load_vae.assert_called_once()
        fresh_vae.to_device.assert_called_once()
        fresh_vae.decode.assert_called_once()
        assert result.shape == (3, 5, 16, 16)


def test_batch_decode_loop_shares_single_vae():
    """Verify that looping over multiple latents with the shared VAE avoids reload."""
    shared_vae = MagicMock()
    shared_vae.decode.return_value = torch.zeros(1, 3, 5, 16, 16)

    prompt_args_list = [
        argparse.Namespace(device="cpu", vae_dtype="bfloat16", trim_tail_frames=0)
        for _ in range(3)
    ]
    latents = [torch.randn(1, 16, 5, 2, 2) for _ in range(3)]
    fake_cfg = MagicMock()

    with patch("musubi_tuner.wan_generate_video.load_vae") as mock_load_vae:
        for latent, p_args in zip(latents, prompt_args_list):
            decode_latent(latent, p_args, fake_cfg, vae=shared_vae)

        mock_load_vae.assert_not_called()
        assert shared_vae.decode.call_count == 3


def test_save_output_propagates_vae():
    """Verify save_output forwards vae to decode_latent."""
    fake_args = argparse.Namespace(
        device="cpu",
        vae_dtype="bfloat16",
        trim_tail_frames=0,
        output_type="video",
        save_path="/tmp",
        seed=42,
        fps=16,
    )
    fake_cfg = MagicMock()
    fake_vae = MagicMock()
    dummy_latent = torch.randn(16, 5, 2, 2)

    with patch("musubi_tuner.wan_generate_video.decode_latent") as mock_decode, \
         patch("musubi_tuner.wan_generate_video.save_video") as mock_save_video:
        mock_decode.return_value = torch.zeros(3, 5, 16, 16)

        save_output(
            latent=dummy_latent,
            args=fake_args,
            cfg=fake_cfg,
            height=16,
            width=16,
            vae=fake_vae,
        )

        assert mock_decode.call_count == 1
        call_args, call_kwargs = mock_decode.call_args
        assert torch.equal(call_args[0], dummy_latent.unsqueeze(0))
        assert call_args[1] == fake_args
        assert call_args[2] == fake_cfg
        assert call_kwargs.get("vae") is fake_vae
        mock_save_video.assert_called_once()
