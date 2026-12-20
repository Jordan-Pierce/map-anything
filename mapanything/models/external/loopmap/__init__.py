# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Inference wrapper for LoopMap."""

import torch

from mapanything.models.external.vggt.utils.rotation import mat_to_quat
from mapanything.utils.geometry import (
    convert_z_depth_to_depth_along_ray,
    depthmap_to_camera_frame,
    get_rays_in_camera_frame,
)


class LoopMapWrapper(torch.nn.Module):
    """Run LoopMap through the MapAnything external model contract.

    Args:
        name: Human-readable model name from the Hydra model config.
        torch_hub_force_reload: Kept for API consistency with other wrappers.
        checkpoint: Local ``.safetensors`` path or Hugging Face repo id.
        max_steps: Maximum number of loop iterations.
        cutoff: Latent-token RMSE threshold for adaptive stopping
            (0 runs exactly ``max_steps`` iterations).

    Input:
        A list of per-view dictionaries with identity-normalized image tensors
        under ``img``, each shaped ``(B, 3, H, W)``.

    Output:
        A list of per-view prediction dictionaries containing point maps,
        camera poses, ray directions, and depth-along-ray, with global
        quantities expressed in the first view's frame.
    """

    def __init__(
        self,
        name,
        torch_hub_force_reload,
        checkpoint="facebook/loopmap",
        max_steps=32,
        cutoff=0.2,
    ):
        super().__init__()
        self.name = name
        self.torch_hub_force_reload = torch_hub_force_reload

        try:
            from loopmap import AdaptiveStoppingConfig, LoopMap
        except ImportError as exc:
            raise ImportError(
                "LoopMap is not importable. Install it with "
                '`pip install -e ".[loopmap]"` from the MapAnything repo.'
            ) from exc

        self.model = LoopMap.from_pretrained(checkpoint)
        self.stopping = AdaptiveStoppingConfig(cutoff=cutoff, max_steps=max_steps)

    def forward(self, views):
        """Forward pass wrapper for LoopMap.

        Args:
            views (List[dict]): Input views. Each view must contain ``img`` with
                shape ``(B, 3, H, W)`` and ``data_norm_type`` equal to
                ``["identity"]``.

        Returns:
            List[dict]: Dense geometry predictions for all input views.
        """
        from loopmap.inference import decode_cameras_and_points

        data_norm_type = views[0]["data_norm_type"][0]
        assert data_norm_type == "identity", (
            "LoopMap expects identity-normalized images"
        )

        # LoopMap handles mixed precision internally
        images = torch.stack([view["img"] for view in views], dim=1)
        height, width = images.shape[-2:]
        predictions = self.model(images, stopping=self.stopping)

        # Need high precision for transformations
        with torch.autocast(images.device.type, enabled=False):
            # LoopMap predicts cameras in its own world frame: express them in view 0's
            camera_to_world, intrinsics, pts3d = decode_cameras_and_points(
                predictions.pose_enc,
                predictions.depth,
                relative_to_first_view=True,
            )

            res = []
            for view_idx in range(len(views)):
                depth_z = predictions.depth[:, view_idx]
                view_intrinsics = intrinsics[:, view_idx]
                pts3d_cam, _ = depthmap_to_camera_frame(depth_z, view_intrinsics)
                _, ray_directions = get_rays_in_camera_frame(
                    view_intrinsics,
                    height,
                    width,
                    normalize_to_unit_sphere=True,
                )
                depth_along_ray = convert_z_depth_to_depth_along_ray(
                    depth_z,
                    view_intrinsics,
                ).unsqueeze(-1)

                res.append(
                    {
                        "pts3d": pts3d[:, view_idx],
                        "pts3d_cam": pts3d_cam,
                        "ray_directions": ray_directions,
                        "depth_along_ray": depth_along_ray,
                        "cam_trans": camera_to_world[:, view_idx, :3, 3],
                        "cam_quats": mat_to_quat(camera_to_world[:, view_idx, :3, :3]),
                    }
                )

        return res
