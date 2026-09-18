"""Regression tests for source-frame discovery in the frame-quality CLI."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evaluate_video_frame_quality",
    ROOT / "scripts" / "evaluate_video_frame_quality.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("directory", ["extracted_frames", "_extracted"])
def test_source_index_supports_batch_and_single_video_layouts(tmp_path: Path, directory: str):
    source_dir = tmp_path / directory / "video"
    source_dir.mkdir(parents=True)
    source = source_dir / "frame_00007.png"
    source.touch()

    assert MODULE._source_index(tmp_path) == {7: source}


def test_source_index_prefers_batch_layout_when_both_exist(tmp_path: Path):
    batch_source = tmp_path / "extracted_frames" / "frame_00003.png"
    single_source = tmp_path / "_extracted" / "video" / "frame_00003.png"
    batch_source.parent.mkdir(parents=True)
    single_source.parent.mkdir(parents=True)
    batch_source.touch()
    single_source.touch()

    assert MODULE._source_index(tmp_path) == {3: batch_source}
