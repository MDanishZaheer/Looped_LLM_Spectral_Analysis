"""Make Times New Roman available in the current Colab runtime."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from looped_reasoning.reporting.style import FONT_DIRECTORY_ENV, FONT_FILES, require_figure_font


# Microsoft Core Fonts archive as distributed by SourceForge.
ARCHIVE_SHA256 = "db56595ec6ef5d3de5c24994f001f03b2a13e37cee27bc25c58f6f43e8f807ab"
ARCHIVE_SIZE = 661728
ARCHIVE_URLS = (
    "https://downloads.sourceforge.net/corefonts/times32.exe",
    "https://netactuate.dl.sourceforge.net/project/corefonts/the%20fonts/final/times32.exe",
)


def download_font_archive(path):
    errors = []
    for url in ARCHIVE_URLS:
        try:
            with urlopen(url, timeout=20) as response:
                data = response.read(ARCHIVE_SIZE + 1)
        except OSError as error:
            errors.append(str(error))
            continue
        if len(data) == ARCHIVE_SIZE and hashlib.sha256(data).hexdigest() == ARCHIVE_SHA256:
            path.write_bytes(data)
            return
        errors.append(f"Archive checksum mismatch from {url}")
    raise RuntimeError(f"Could not download the verified Times New Roman archive. {' | '.join(errors)}")


def install_times_new_roman(destination):
    os.environ[FONT_DIRECTORY_ENV] = str(destination)
    try:
        return require_figure_font()
    except RuntimeError:
        pass

    cabextract = shutil.which("cabextract")
    if cabextract is None:
        apt = ["apt-get"] if os.geteuid() == 0 else ["sudo", "apt-get"]
        subprocess.run([*apt, "-qq", "update"], check=True)
        subprocess.run([*apt, "-qq", "install", "-y", "--no-install-recommends", "cabextract"], check=True)
        cabextract = "cabextract"

    with TemporaryDirectory(prefix="atml-times-new-roman-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        archive = staging / "times32.exe"
        download_font_archive(archive)
        subprocess.run([cabextract, "-q", "-L", "-d", str(staging), str(archive)], check=True)
        if not all((staging / name).is_file() for name in FONT_FILES):
            raise RuntimeError("The Times New Roman archive lacks an expected font face.")
        destination.mkdir(parents=True, exist_ok=True)
        for name in FONT_FILES:
            (staging / name).replace(destination / name)
    return require_figure_font()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    print(f"Figure font ready: {install_times_new_roman(arguments.destination)}")
