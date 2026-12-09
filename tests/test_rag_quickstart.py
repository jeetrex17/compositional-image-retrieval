from hashlib import sha256
from io import BytesIO

import pytest

from scripts import rag_quickstart as demo


def test_sample_download_is_verified_reused_and_repairs_corrupt_cache(
    tmp_path, monkeypatch
):
    content = b"a pinned sample photo"
    monkeypatch.setattr(demo, "PHOTOS", {139: sha256(content).hexdigest()})
    calls = []

    def download(url, timeout):
        calls.append(url)
        assert timeout == 60
        return BytesIO(content)

    monkeypatch.setattr(demo, "urlopen", download)
    images = demo.sample_photos(tmp_path)
    assert images[139].read_bytes() == content
    assert demo.sample_photos(tmp_path) == images
    assert len(calls) == 1
    assert (
        calls[0]
        == "https://s3.amazonaws.com/images.cocodataset.org/val2017/000000000139.jpg"
    )
    images[139].write_bytes(b"corrupt")
    demo.sample_photos(tmp_path)
    assert len(calls) == 2
    assert images[139].read_bytes() == content


def test_corrupt_download_is_not_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "PHOTOS", {139: sha256(b"expected").hexdigest()})
    monkeypatch.setattr(demo, "urlopen", lambda *a, **k: BytesIO(b"wrong content"))
    with pytest.raises(ValueError, match="SHA-256"):
        demo.sample_photos(tmp_path)
    assert not (tmp_path / "000000000139.jpg").exists()
