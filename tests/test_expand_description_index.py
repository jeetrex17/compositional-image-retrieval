from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from cir.search import SearchIndex
from scripts.expand_description_index import extend_index


class Encoder:
    model_id = "fixture"

    def encode_images(self, images):
        return [[0, 1] for image in images]


def setup_gallery(tmp_path, names):
    base = tmp_path / "base"
    SearchIndex.build([1], [[1, 0]], model_id="fixture").save(base)
    payload = BytesIO()
    Image.new("RGB", (4, 4)).save(payload, format="JPEG")
    archive = tmp_path / "previews.zip"
    with ZipFile(archive, "w") as output:
        for name in names:
            output.writestr(name, payload.getvalue())
    return base, archive, tmp_path / "expanded"


def test_extends_gallery_and_keeps_existing_vectors(tmp_path):
    base, archive, output = setup_gallery(tmp_path, ["train2017/000000000002.jpg"])
    extend_index(base, archive, output, Encoder(), batch_size=1)
    index = SearchIndex.load(output)
    assert index.model_id == "fixture"
    ids, scores = index.search([[1, 0], [0, 1]], 1)
    assert ids.tolist() == [[1], [2]]
    np.testing.assert_allclose(scores, 1)
    assert SearchIndex.load(base).image_ids.tolist() == [1]


@pytest.mark.parametrize("name", ["train2017/000000000001.jpg", "../file.jpg"])
def test_rejects_overlapping_or_invalid_image_id_before_publishing(tmp_path, name):
    base, archive, output = setup_gallery(tmp_path, [name])
    with pytest.raises(ValueError):
        extend_index(base, archive, output, Encoder(), batch_size=1)
    assert not (output / "index.npz").exists()


def test_bad_batch_preserves_previous_published_index(tmp_path):
    class WrongDimension(Encoder):
        def encode_images(self, images):
            return [[1]]

    base, archive, output = setup_gallery(tmp_path, ["train2017/000000000002.jpg"])
    SearchIndex.build([5], [[1, 1]], model_id="fixture").save(output)
    with pytest.raises(ValueError, match="dimensions"):
        extend_index(base, archive, output, WrongDimension(), batch_size=1)
    assert SearchIndex.load(output).image_ids.tolist() == [5]


def test_requires_matching_encoder_and_separate_directory(tmp_path):
    base, archive, output = setup_gallery(tmp_path, ["train2017/000000000002.jpg"])
    encoder = Encoder()
    with pytest.raises(ValueError, match="separate output"):
        extend_index(base, archive, base, encoder)

    class OtherEncoder(Encoder):
        model_id = "different"

    with pytest.raises(ValueError, match="base index model"):
        extend_index(base, archive, output, OtherEncoder())
