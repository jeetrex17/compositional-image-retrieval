import json
import math

import numpy as np
from PIL import Image
import pytest
import torch
from transformers import (
    BertTokenizerFast,
    BlipConfig,
    BlipForImageTextRetrieval,
    BlipImageProcessor,
    BlipProcessor,
    CLIPConfig,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    CLIPTokenizer,
)


@pytest.fixture
def clip_checkpoint(tmp_path):
    vocab = tmp_path / "vocab.json"
    vocab.write_text(
        json.dumps({"a</w>": 0, "b</w>": 1, "<|startoftext|>": 2, "<|endoftext|>": 3})
    )
    merges = tmp_path / "merges.txt"
    merges.write_text("#version: 0.2\n")
    CLIPProcessor(
        image_processor=CLIPImageProcessor(size={"shortest_edge": 16}, crop_size=16),
        tokenizer=CLIPTokenizer(vocab_file=str(vocab), merges_file=str(merges)),
    ).save_pretrained(tmp_path)
    CLIPModel(
        CLIPConfig(
            projection_dim=8,
            text_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 4,
                "max_position_embeddings": 8,
                "bos_token_id": 2,
                "eos_token_id": 3,
                "pad_token_id": 3,
            },
            vision_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "image_size": 16,
                "patch_size": 8,
            },
        )
    ).save_pretrained(tmp_path)
    return tmp_path


@pytest.fixture
def blip_checkpoint(tmp_path):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\n")
    BlipProcessor(
        image_processor=BlipImageProcessor(size={"height": 16, "width": 16}),
        tokenizer=BertTokenizerFast(vocab_file=str(vocab)),
    ).save_pretrained(tmp_path)
    model = BlipForImageTextRetrieval(
        BlipConfig(
            image_text_hidden_size=8,
            text_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 7,
                "max_position_embeddings": 8,
                "pad_token_id": 0,
            },
            vision_config={
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "image_size": 16,
                "patch_size": 8,
            },
        )
    )
    with torch.no_grad():
        model.itm_head.weight.zero_()
        model.itm_head.bias.copy_(torch.tensor([0.0, math.log(3)]))
    model.save_pretrained(tmp_path)
    return tmp_path


def test_clip_encodes_rgb_and_grayscale_images_as_float32(clip_checkpoint):
    from cir.models import CLIPEncoder

    encoder = CLIPEncoder(str(clip_checkpoint), device="cpu")
    images = [Image.new("RGB", (24, 16), "red"), Image.new("L", (16, 16), 80)]
    result = encoder.encode_images(images)
    assert result.shape == (2, 8)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert not np.allclose(result[0], result[1])


def test_clip_truncates_to_checkpoint_context_window(clip_checkpoint):
    from cir.models import CLIPEncoder

    encoder = CLIPEncoder(str(clip_checkpoint), device="cpu")
    result = encoder.encode_texts(["a a a a a a", "a a a a a a b b b", "b"])
    assert result.shape == (3, 8)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result[0], result[1], atol=1e-6)
    assert not np.allclose(result[0], result[2])


def test_clip_preserves_dimension_for_empty_batch(clip_checkpoint):
    from cir.models import CLIPEncoder

    encoder = CLIPEncoder(str(clip_checkpoint), device="cpu")
    assert encoder.encode_images([]).shape == (0, 8)
    assert encoder.encode_texts([]).shape == (0, 8)


@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_blip_returns_one_match_probability_per_pair(blip_checkpoint, device):
    from cir.models import BLIPReranker

    model = BLIPReranker(str(blip_checkpoint), device=device)
    images = [Image.new("RGB", (16, 16), "red"), Image.new("L", (16, 16), 80)]
    result = model.score_pairs(images, ["a b a b a b a b a b", "b"])
    np.testing.assert_allclose(result, np.array([0.75, 0.75]), atol=1e-6)
    assert result.dtype == np.float32


def test_blip_rejects_mismatched_pair_counts(blip_checkpoint):
    from cir.models import BLIPReranker

    model = BLIPReranker(str(blip_checkpoint), device="cpu")
    with pytest.raises(ValueError, match="same number"):
        model.score_pairs([], ["a"])
    assert model.score_pairs([], []).shape == (0,)


def test_clip_loads_checkpoint_with_tokenizer_json_only(clip_checkpoint):
    from transformers import CLIPTokenizerFast

    from cir.models import CLIPEncoder

    CLIPTokenizerFast.from_pretrained(clip_checkpoint).save_pretrained(clip_checkpoint)
    (clip_checkpoint / "vocab.json").unlink()
    (clip_checkpoint / "merges.txt").unlink()

    encoder = CLIPEncoder(str(clip_checkpoint), "cpu")

    assert encoder.encode_texts(["a"]).shape == (1, 8)
