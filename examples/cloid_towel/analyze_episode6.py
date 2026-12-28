"""Inspect the original Episode 6 RGB and gripper signals without advancing a simulator."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from alignment import ArmIK
from PIL import Image, ImageDraw, ImageFont
from robot import DEFAULT_DATA, DEFAULT_URDF, FPS, Robot, load_episode
from sequence_expert import FINISH

# Boundaries were annotated on the physical recording, not on the synthetic clock.
STAGES = [
    (0, "양손 접근", "가까운 변의 양쪽 끝에 손을 맞춘다"),
    (203, "양손 파지", "양쪽 그리퍼를 닫는다"),
    (233, "당기기와 들기", "가까운 변을 몸쪽으로 당기고 들어 올린다"),
    (333, "첫 번째 접기", "가까운 변을 먼 변 쪽으로 넘긴다"),
    (392, "놓기와 재접근", "왼손은 물러나고 오른손은 겹친 끝으로 이동한다"),
    (508, "오른손 재파지", "오른쪽 끝을 잡고 바깥쪽으로 당긴다"),
    (565, "두 번째 접기", "오른손을 들어 왼쪽으로 넘긴다"),
    (673, "정렬 준비", "오른손을 열고 새로 생긴 접힌 선에 접근한다"),
    (744, "최종 정렬", "접힌 쪽을 잡아 낮게 유지하며 오른쪽으로 옮긴다"),
    (825, "놓기와 복귀", "그리퍼를 열고 양손을 초기 위치로 돌린다"),
]


def frames(root: Path, key: str, width: int, height: int) -> Iterator[np.ndarray]:
    name = "observation.images." + key
    meta = pq.read_table(root / "meta/episodes", filters=[("episode_index", "=", 6)])

    def get(field: str) -> float:
        return meta[f"videos/{name}/{field}"][0].as_py()

    template = json.loads((root / "meta/info.json").read_text())["video_path"]
    path = template.format(
        video_key=name, chunk_index=int(get("chunk_index")), file_index=int(get("file_index"))
    )
    with av.open(str(root / path)) as src:
        first = round(get("from_timestamp") * FPS)
        s = src.streams.video[0]
        s.thread_count = 3
        src.seek(int((first - 1) / (FPS * s.time_base)), stream=s)
        count = 0
        for f in src.decode(video=0):
            i = round(f.pts * f.time_base * FPS) - first
            if i < 0:
                continue
            if i > FINISH:
                break
            if i != count:
                raise ValueError(f"Missing or repeated {name} frame {count}")
            yield f.reformat(width=width, height=height, format="rgb24").to_ndarray()
            count += 1
        if count != FINISH + 1:
            raise ValueError(f"Incomplete {name} recording")


def annotate(root: Path, out: Path, state: np.ndarray) -> None:
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
    large = ImageFont.truetype(font, 30, index=1)
    small = ImageFont.truetype(font, 22, index=1)
    mint = "#79e3cb"
    streams = [
        frames(root, "top_head", 640, 400),
        frames(root, "hand_left", 480, 396),
        frames(root, "hand_right", 480, 396),
    ]
    with av.open(str(out), "w", options={"movflags": "+faststart"}) as video:
        enc = video.add_stream("libx264", rate=FPS)
        enc.width, enc.height, enc.pix_fmt = 1600, 540, "yuv420p"
        enc.options = {"crf": "18", "preset": "fast", "threads": "6"}
        for i, (head, left, right) in enumerate(zip(*streams, strict=True)):
            k = max(j for j, (start, _, _) in enumerate(STAGES) if i >= start)
            _, phase, detail = STAGES[k]
            title = Image.new("RGB", (1600, 136), "#102331")
            d = ImageDraw.Draw(title)
            d.text((20, 32), f"{k + 1:02d}   {phase}", font=large, anchor="lm", fill=mint)
            d.text((394, 33), detail, font=small, anchor="lm", fill="white")
            d.text(
                (1576, 33),
                f"EP 06       {i:03d} / 887       {i / FPS:05.2f} s",
                font=small,
                anchor="rm",
                fill="white",
            )
            d.text((20, 102), "헤드 카메라", font=small, anchor="lm", fill="white")
            for j, (x, side) in enumerate([(660, "왼손"), (1140, "오른손")]):
                ratio = np.clip(1 + state[i, 14 + j] / 0.785, 0, 1)
                d.text((x, 102), side, font=small, anchor="lm", fill="white")
                d.text((x + 430, 102), f"닫힘  {ratio:.0%}", font=small, anchor="rm", fill=mint)
            pixels = np.zeros((540, 1600, 3), dtype=np.uint8)
            pixels[:136] = np.asarray(title)
            pixels[136:140, : round(1600 * (i + 1) / 888)] = [121, 227, 203]
            pixels[140:, :640] = head
            pixels[142:538, 640:1120] = left
            pixels[142:538, 1120:] = right
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            frame.time_base = Fraction(1, FPS)
            video.mux(enc.encode(frame))
        video.mux(enc.encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    ep = load_episode(args.dataset, 6, FINISH)
    ik = ArmIK(Robot(args.urdf, ep, kinematics_only=True))
    pads = np.stack([ik.pose(q)[0] for q in ep.state])
    stages = []
    for j, (a, name, note) in enumerate(STAGES):
        b = STAGES[j + 1][0] if j + 1 < len(STAGES) else FINISH + 1
        segment = pads[a:b]
        stages.append(
            {
                "name": name,
                "description": note,
                "start_frame": a,
                "end_frame_inclusive": b - 1,
                "start_s": round(a / FPS, 3),
                "end_s_exclusive": round(b / FPS, 3),
                "pad_xyz_range_mm_lr": (np.ptp(segment, axis=0) * 1000).round(1).tolist(),
            }
        )
    transitions = {}
    for key, arr in (("action", ep.action), ("state", ep.state)):
        transitions[key] = [(np.flatnonzero(np.diff(q > -0.785 / 2)) + 1).tolist() for q in arr[:, 14:].T]
    report = {
        "episode": 6,
        "fps": FPS,
        "frames": len(pads),
        "gripper_half_crossings_lr": transitions,
        "right_pad_slide_y_mm_765_to_811": round(float((pads[811, 1, 1] - pads[765, 1, 1]) * 1000), 1),
        "right_pad_xyz_mm_811": (1000 * pads[811, 1]).round(1).tolist(),
        "stages": stages,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "episode6_subtasks.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    if args.video:
        annotate(args.dataset, args.output / "episode6_subtasks.mp4", ep.state)


if __name__ == "__main__":
    main()
