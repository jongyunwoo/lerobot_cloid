import copy
import dataclasses
import logging

from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

from lerobot.datasets import (
    EpisodeAwareSampler,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)
from lerobot.utils.constants import ACTION, OBS_STATE


# ============================================================
# CLOID E4 Feature Selection
# ============================================================

STATE_IDX = [
    0, 1,                   # Gripper position
    *range(78, 92),         # Arm joint position
    *range(106, 120),       # Arm joint velocity
]

ACTION_IDX = [
    0, 1,                   # Gripper command
    *range(16, 30),         # Arm joint position command
]


def project_batch(
    batch: dict[str, Any],
) -> dict[str, Any]:

    if batch[OBS_STATE].shape[-1] != 223:
        raise ValueError("Expected 223D observation.state")

    if batch[ACTION].shape[-1] != 42:
        raise ValueError("Expected 42D action")

    return {
        **batch,
        OBS_STATE: batch[OBS_STATE][..., STATE_IDX],
        ACTION: batch[ACTION][..., ACTION_IDX],
    }


# ============================================================
# Metadata and Normalization
# ============================================================

def policy_metadata(
    meta: LeRobotDatasetMetadata,
) -> LeRobotDatasetMetadata:

    if meta.stats is None:
        raise ValueError("Dataset stats are missing")

    if meta.fps != 30:
        raise ValueError("Expected 30 FPS")

    output = copy.copy(meta)

    features = dict(meta.features)
    stats = dict(meta.stats)

    grippers = [
        "left_gripper",
        "right_gripper",
    ]

    positions = [
        f"joint_position_{i}" for i in range(14)
    ]

    velocities = [
        f"joint_velocity_{i}" for i in range(14)
    ]

    mappings = (
        (
            OBS_STATE,
            223,
            STATE_IDX,
            grippers + positions + velocities,
        ),
        (
            ACTION,
            42,
            ACTION_IDX,
            grippers + positions,
        ),
    )

    for key, original_dim, indices, names in mappings:

        feature = meta.features[key]

        if tuple(feature["shape"]) != (original_dim,):
            raise ValueError(
                f"Unexpected shape for {key}: {feature['shape']}"
            )

        # Policy가 사용하는 feature dimension 변경
        features[key] = {
            "dtype": feature["dtype"],
            "shape": (len(indices),),
            "names": names,
        }

        # Quantile normalization 확인
        if not {"q01", "q99"}.issubset(stats[key]):
            raise ValueError(f"Missing quantiles for {key}")

        # Normalization statistics 변경
        projected_stats = {}

        for stat_name, value in stats[key].items():

            arr = np.asarray(value)

            if stat_name == "count" and arr.size == 1:
                projected_stats[stat_name] = arr.copy()

            elif arr.shape == (original_dim,):
                projected_stats[stat_name] = arr[indices].copy()

            else:
                raise ValueError(
                    f"Unexpected stats shape: "
                    f"{key}.{stat_name} {arr.shape}"
                )

        stats[key] = projected_stats

    output.info = dataclasses.replace(
        meta.info,
        features=features,
    )

    output.stats = stats

    return output

# ============================================================
# First Left Gripper Close Detection
# ============================================================

def first_left_close(
    values: np.ndarray,
) -> int | None:

    armed = False

    for i in range(len(values) - 2):

        if values[i] < -0.60:
            armed = True

        elif (
            armed
            and values[i] >= -0.3925
            and np.all(values[i:i+3] >= -0.3925)
        ):
            return i

    return None


# ============================================================
# Extract Pre-grasp Frames
# ============================================================

def pregrasp_rows(
    dataset: LeRobotDataset,
) -> np.ndarray:

    table = dataset.hf_dataset.data

    episodes = (
        table.column("episode_index")
        .to_numpy()
        .reshape(-1)
    )

    frames = (
        table.column("frame_index")
        .to_numpy()
        .reshape(-1)
    )

    actions = (
        table.column(ACTION)
        .combine_chunks()
        .flatten()
        .to_numpy()
        .reshape(len(episodes), 42)
    )

    rows = []

    for ep in np.unique(episodes):

        ids = np.flatnonzero(episodes == ep)
        ids = ids[np.argsort(frames[ids])]

        if np.any(np.diff(frames[ids]) != 1):
            raise ValueError(
                f"Non-contiguous frames in episode {ep}"
            )

        # Left gripper command
        left_gripper = actions[ids, 0]

        grasp_idx = first_left_close(left_gripper)

        if grasp_idx is None:
            logging.warning(
                "No left close in episode %s", ep
            )
            continue

        # Grasp 직전 1초
        start = max(0, grasp_idx - 30)
        end = grasp_idx

        rows.extend(ids[start:end])

    return np.asarray(rows, dtype=np.int64)


# ============================================================
# E4 Grasp-aware Sampler
# ============================================================

class FirstLeftSampler(EpisodeAwareSampler):

    def configure(
        self,
        dataset: LeRobotDataset,
        ratio: float,
    ) -> None:

        if not 0.0 <= ratio <= 1.0:
            raise ValueError(
                "Sampling ratio must be between 0 and 1"
            )

        # 전체 epoch 크기 유지
        self.n_focus = round(len(self) * ratio)

        # 기존 LeRobot에서 학습 가능한 frame
        self.valid = torch.tensor(
            self.indices,
            dtype=torch.long,
        )

        # 최초 왼손 파지 직전 frame
        grasp_rows = pregrasp_rows(dataset)

        # 학습 데이터에 포함된 frame만 사용
        pool = np.intersect1d(
            grasp_rows,
            self.valid.numpy(),
        )

        self.pool = torch.from_numpy(pool)

        if self.n_focus > 0 and len(self.pool) == 0:
            raise ValueError("No grasp frames detected")

        logging.info(
            "CLOID E4 | valid=%d | grasp_pool=%d "
            "| uniform=%d | focused=%d",
            len(self),
            len(self.pool),
            len(self) - self.n_focus,
            self.n_focus,
        )

    def _iter_epoch(
        self,
        epoch: int,
        start: int,
    ) -> Iterator[int]:

        # E3 uniform sampling 지원
        if self.n_focus == 0:
            yield from super()._iter_epoch(epoch, start)
            return

        rng = self._epoch_generator(epoch)

        n = len(self)
        n_uniform = n - self.n_focus

        # 80% Uniform sampling
        uniform = self.valid[
            torch.randperm(
                n,
                generator=rng,
            )[:n_uniform]
        ]

        # 20% Grasp sampling
        focused = self.pool[
            torch.randint(
                len(self.pool),
                (self.n_focus,),
                generator=rng,
            )
        ]

        # Combine
        order = torch.cat(
            [uniform, focused]
        )

        # Shuffle
        order = order[
            torch.randperm(
                n,
                generator=rng,
            )
        ]

        # Resume 학습 지원
        yield from order[start:].tolist()