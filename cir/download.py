"""Download and verify the official COCO 2017 validation data."""

import hashlib
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


@dataclass(frozen=True)
class _Archive:
    url: str
    sha256: str
    member_pattern: str


# SHA-256 digests published by TensorFlow Datasets for these official COCO URLs.
_ARCHIVES = (
    _Archive(
        url="http://images.cocodataset.org/zips/val2017.zip",
        sha256="4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
        member_pattern=r"val2017/[0-9]{12}\.jpg",
    ),
    _Archive(
        url="http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
        sha256="113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
        member_pattern=r"annotations/captions_val2017\.json",
    ),
)
_DOWNLOAD_ATTEMPTS = 3


def download_coco(data_dir: Path) -> None:
    """Prepare the COCO validation JPEGs and caption annotations in data_dir."""
    cache = data_dir / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    verified = tuple(_local_archive(spec, cache) for spec in _ARCHIVES)
    for spec, path in zip(_ARCHIVES, verified, strict=True):
        _extract_members(path, data_dir, spec.member_pattern)


def _local_archive(spec: _Archive, cache: Path) -> Path:
    path = cache / spec.url.rsplit("/", 1)[1]
    if path.is_file() and _digest(path) == spec.sha256:
        return path

    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            _download_archive(spec, path)
        except OSError as exc:
            if attempt == _DOWNLOAD_ATTEMPTS - 1:
                raise OSError(
                    f"Could not download {path.name} from {spec.url}: {exc}"
                ) from exc
        else:
            return path

    raise AssertionError("download retries must return or raise")


def _download_archive(spec: _Archive, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        partial = Path(output.name)
        try:
            with urlopen(spec.url, timeout=60) as response:
                shutil.copyfileobj(response, output)
            output.close()
            if _digest(partial) != spec.sha256:
                raise ValueError(f"SHA-256 verification failed for {path.name}")
            os.replace(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _extract_members(path: Path, data_dir: Path, member_pattern: str) -> None:
    with ZipFile(path) as archive:
        members = [
            entry
            for entry in archive.infolist()
            if re.fullmatch(member_pattern, entry.filename)
        ]
        if not members:
            raise ValueError(f"No expected validation files found in {path.name}")
        for member in members:
            destination = data_dir / member.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    with archive.open(member) as source:
                        shutil.copyfileobj(source, output)
                    output.close()
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
