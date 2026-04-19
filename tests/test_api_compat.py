import pytest

pytest.importorskip("trimesh")
pytest.importorskip("scipy")

import body_scan.pipeline as pipeline
import main


def test_main_compat_exports_match_pipeline():
    assert main.run_scan is pipeline.run_scan
    assert main.segment_person is pipeline.segment_person
    assert main.fit_smplx is pipeline.fit_smplx
    assert main.measure_mesh is pipeline.measure_mesh
    assert main.HAS_REMBG == pipeline.HAS_REMBG
    assert main.HAS_MEDIAPIPE == pipeline.HAS_MEDIAPIPE
