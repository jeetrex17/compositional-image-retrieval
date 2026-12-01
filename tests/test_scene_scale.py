import json

import pytest

from cir.scene_index import SceneIndex
from cir.scene_scale import main


def test_fixed_queries_exact_and_storage_auditable(tmp_path):
    idx = SceneIndex.build(
        [
            dict(
                image_id=str(i),
                detections=[
                    dict(label=c, score=0.9, box=[x, 0, x + 0.04, 0.4])
                    for c, x in [
                        ("dog", 0.1),
                        ("person", 0.4),
                        ("bicycle", 0.9),
                        ("bottle", 0.2),
                        ("cup", 0.45),
                        ("bottle", 0.8),
                    ]
                ],
            )
            for i in range(120)
        ]
    )
    path = tmp_path / "input.npz"
    idx.save(path)
    dst = tmp_path / "timing.json"
    args = ["--index", str(path), "--repeats", "2", "--output", str(dst)]
    assert main(args) == 0
    result = json.loads(dst.read_text())
    assert result["images"] == 120 and result["storage"]["region_bytes"] == 120 * 96
    assert result["storage"]["archive_bytes"] == path.stat().st_size
    assert result["queries"][0]["hits"] == 10
    for method in ("pruned", "exhaustive"):
        assert result["timings"][method]["n"] == 2 * len(result["queries"])
    with pytest.raises(SystemExit):
        main(args)


def test_timing_rejects_invalid_repeats(tmp_path):
    with pytest.raises(SystemExit):
        main(
            [
                "--index",
                "missing.npz",
                "--output",
                str(tmp_path / "never"),
                "--repeats",
                "0",
            ]
        )
