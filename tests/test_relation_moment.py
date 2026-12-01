import json

import numpy as np
import pytest
import torch

from cir import relation_moment as moment


def test_map_value_contribution_and_horizontal_flip():
    head = torch.nn.Module()
    head.attention = torch.nn.MultiheadAttention(2, 1, batch_first=True)
    with torch.no_grad():
        head.attention.in_proj_weight.zero_()
        head.attention.in_proj_weight[4:].copy_(torch.eye(2))
        head.attention.in_proj_bias.zero_()
        head.attention.out_proj.weight.copy_(torch.eye(2))
        head.attention.out_proj.bias.zero_()
    head.layernorm = torch.nn.Identity()
    head.mlp = torch.nn.Identity()
    patches = torch.tensor([[[0.0, 1.0], [1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]])
    assert torch.allclose(
        moment.horizontal_moment(patches, head), torch.tensor([[1.0, 0.0]])
    )
    flipped = patches[:, [1, 0, 3, 2]]
    assert torch.allclose(
        moment.horizontal_moment(flipped, head), torch.tensor([[-1.0, 0.0]])
    )
    with pytest.raises(ValueError, match="square"):
        moment.horizontal_moment(patches[:, :3], head)


def test_query_scores_invariant_to_gallery_and_query_permutation():
    pools = np.eye(2)
    xi = np.array([[1.0, 0.0], [-1.0, 0.0]])
    queries = np.array([[0.0, 1.0], [1.0, 0.0]])
    noun_delta = np.array([[1.0, 0.0], [-1.0, 0.0]])
    scores = moment.score_channels(pools, xi, queries, noun_delta)
    assert np.array_equal(scores["moment"], [[1.0, -1.0], [-1.0, 1.0]])
    perm = moment.score_channels(pools[::-1], xi[::-1], queries[::-1], noun_delta[::-1])
    for key in scores:
        np.testing.assert_allclose(scores[key], perm[key][::-1, ::-1])


def test_cli_fixed_protocol(tmp_path, monkeypatch):
    rows = [
        dict(
            subject="pencil",
            object="box",
            subset="A",
            group="A/pencil/box",
            relation=r,
            image_id=i,
            path=f"{i}.jpg",
            caption=f"caption {i}",
        )
        for r, i in [("left", "l"), ("right", "r")]
    ]
    m = tmp_path / "manifest.jsonl"
    m.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(
        moment,
        "encode",
        lambda *args: (
            np.eye(2),
            np.array([[1.0, 0.0], [-1.0, 0.0]]),
            np.eye(2),
            np.array([[1.0, 0.0], [-1.0, 0.0]]),
        ),
    )
    monkeypatch.setattr(moment, "load_checkpoint", lambda *a: object())
    output = tmp_path / "run"
    moment.main(
        ["--manifest", str(m), "--checkpoint", str(tmp_path), "--output", str(output)]
    )
    out = json.loads((output / "summary.json").read_text())
    assert out["all"]["moment"]["strict_correct"] == 1
    assert out["subset_A_authors_pair_scaling"]["individual_correct"] == 2
    with pytest.raises(FileExistsError):
        moment.main(["--manifest", str(m), "--output", str(output)])


def test_real_tiny_siglip_encoder_produces_both_index_channels(tmp_path, monkeypatch):
    from PIL import Image
    from transformers import AutoProcessor, BatchEncoding, SiglipConfig, SiglipModel

    config = SiglipConfig(
        text_config=dict(
            vocab_size=8,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=4,
        ),
        vision_config=dict(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=8,
            patch_size=4,
        ),
    )
    SiglipModel(config).save_pretrained(tmp_path)
    rows = [
        dict(
            subject="box",
            object="cup",
            relation=side,
            path=side + ".jpg",
            image_id=side,
            caption="caption " + side,
        )
        for side in ["left", "right"]
    ]
    for idx, row in enumerate(rows):
        Image.new("RGB", (8, 8), (20 * idx, 80, 100)).save(tmp_path / row["path"])

    def processor(**kwargs):
        if "images" in kwargs:
            array = np.stack(
                [np.array(im).transpose(2, 0, 1) for im in kwargs["images"]]
            )
            return BatchEncoding(
                {"pixel_values": torch.tensor(array, dtype=torch.float32) / 255}
            )
        ids = [
            [1, 2, 3, 4] if "box" in text else [1, 2, 3, 5] for text in kwargs["text"]
        ]
        return BatchEncoding({"input_ids": torch.tensor(ids)})

    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda cls: processor)
    vectors = moment.encode([tuple(rows)], ["box", "cup"], tmp_path, tmp_path, "cpu", 2)
    assert all(v.shape == (2, 8) and np.isfinite(v).all() for v in vectors)
    np.testing.assert_allclose(vectors[3][0], -vectors[3][1])


def test_binary_index_is_96_bytes_and_matches_hamming_exhaustive():
    rng = np.random.default_rng(8)
    features = rng.normal(size=(5, 768)).astype(np.float32)
    codes, query_codes = moment.hash_vectors(features, -features)
    assert codes.shape == (5, 48) and codes.dtype == np.uint8
    np.testing.assert_array_equal(query_codes, np.bitwise_not(codes))
    scores = moment.hamming_scores(codes, query_codes)
    assert np.all(scores.diagonal() == -1)
    signs = np.unpackbits(codes, axis=1).astype(float) * 2 - 1
    np.testing.assert_allclose(scores, -signs @ signs.T / 384, atol=1e-7)
    packed, got = moment._binary_channels(features, features, -features, -features)
    assert packed.shape == (5, 96)
    assert got.shape == (5, 5)
    np.testing.assert_array_equal(
        got, moment._binary_channels(features, features, -features, -features)[1]
    )
