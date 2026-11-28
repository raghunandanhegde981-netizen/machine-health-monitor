"""Safely download and validate the UCI AI4I 2020 dataset.

The script reads the official UCI ZIP archive, extracts only the expected CSV,
validates its schema with the application data layer, and atomically installs it
at data/raw/ai4i2020.csv. It never generates or substitutes synthetic rows.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import config  # noqa: E402
from src.data_loader import DatasetError, load_dataset_with_summary  # noqa: E402

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i+2020+predictive+maintenance+dataset.zip"
)
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset"
ARCHIVE_MEMBER = "ai4i2020.csv"
MAX_ARCHIVE_BYTES = 50 * 1024 * 1024
MAX_CSV_BYTES = 50 * 1024 * 1024


class DownloadError(RuntimeError):
    """An actionable download or extraction error."""


def _download_archive(destination: Path) -> None:
    request = urllib.request.Request(
        DATASET_URL,
        headers={
            "User-Agent": "MachineHealthMonitor/0.2 (educational project)",
            "Accept": "application/zip,*/*",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            with destination.open("wb") as output:
                total = 0
                while True:
                    chunk = response.read(1_048_576)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        raise DownloadError(
                            "The download exceeded the 50 MB safety limit. "
                            "No file was installed."
                        )
                    output.write(chunk)
    except urllib.error.HTTPError as exc:
        raise DownloadError(
            f"The dataset server returned HTTP {exc.code}. Try again later or use "
            "the manual download link."
        ) from exc
    except urllib.error.URLError as exc:
        raise DownloadError(
            "The dataset could not be downloaded because the network connection "
            "failed. Check the internet connection or use the manual download link."
        ) from exc
    except (TimeoutError, OSError) as exc:
        raise DownloadError(
            "The download was interrupted. Check the internet connection and retry."
        ) from exc


def _extract_csv(archive_path: Path, csv_path: Path) -> None:
    if not zipfile.is_zipfile(archive_path):
        raise DownloadError(
            "The downloaded file is not a valid ZIP archive. The server may have "
            "returned an error page. Try again or download the CSV manually."
        )
    try:
        with zipfile.ZipFile(archive_path) as archive:
            matches = [
                info
                for info in archive.infolist()
                if not info.is_dir() and Path(info.filename).name.lower() == ARCHIVE_MEMBER
            ]
            if len(matches) != 1:
                raise DownloadError(
                    "The archive does not contain exactly one ai4i2020.csv file. "
                    "Use the manual download link."
                )
            member = matches[0]
            if member.file_size > MAX_CSV_BYTES:
                raise DownloadError("The CSV inside the archive is larger than expected.")
            with archive.open(member) as source:
                data = source.read(MAX_CSV_BYTES + 1)
    except zipfile.BadZipFile as exc:
        raise DownloadError(
            "The downloaded archive is damaged. Retry the download."
        ) from exc
    if len(data) > MAX_CSV_BYTES:
        raise DownloadError("The CSV inside the archive is larger than expected.")
    csv_path.write_bytes(data)


def _install_csv(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".ai4i2020_",
        suffix=".csv.tmp",
        dir=destination.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, destination)
    except OSError as exc:
        raise DownloadError(
            "The validated dataset could not be written to data\\raw. Check folder "
            "permissions, free disk space, and OneDrive sync locks."
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)


def _report_existing() -> int:
    if not config.DATASET_PATH.exists():
        return 0
    try:
        frame, summary = load_dataset_with_summary(config.DATASET_PATH)
    except DatasetError as exc:
        print(f"Existing dataset is present but invalid: {exc}")
        print("Re-run this command with --force to replace it with the official dataset.")
        return 1
    except Exception:
        print(
            "The existing dataset could not be checked safely. Re-run with --force "
            "to replace it with a freshly validated official download."
        )
        return 1
    print(f"Dataset already present and valid: {summary.source_path}")
    print(
        f"Records: {len(frame):,} | Columns: {len(frame.columns)} | "
        f"Recorded failures: {summary.failure_count_yes:,} "
        f"({summary.failure_rate:.2%})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download and validate the UCI AI4I 2020 Predictive Maintenance dataset."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing dataset file after the new download validates.",
    )
    args = parser.parse_args()

    if config.DATASET_PATH.exists() and not args.force:
        return _report_existing()

    print("Downloading the official UCI AI4I 2020 dataset...")
    try:
        with tempfile.TemporaryDirectory(prefix="ai4i2020_") as temporary_dir:
            temporary_path = Path(temporary_dir)
            archive_path = temporary_path / "dataset.zip"
            csv_path = temporary_path / ARCHIVE_MEMBER
            _download_archive(archive_path)
            _extract_csv(archive_path, csv_path)
            frame, summary = load_dataset_with_summary(csv_path)
            checksum = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            _install_csv(csv_path, config.DATASET_PATH)
    except DatasetError as exc:
        print(f"ERROR: {exc}")
        print(f"Manual download page: {DATASET_PAGE}")
        return 1
    except DownloadError as exc:
        print(f"ERROR: {exc}")
        print(f"Manual download page: {DATASET_PAGE}")
        return 1
    except OSError as exc:
        print("ERROR: A local file operation failed. Check permissions and disk space.")
        print(f"Details: {exc}")
        print(f"Manual download page: {DATASET_PAGE}")
        return 1
    except Exception:
        print(
            "ERROR: An unexpected download error occurred. No file was installed "
            "unless the success message above appeared."
        )
        print(f"Manual download page: {DATASET_PAGE}")
        return 1

    print(f"Dataset installed: {config.DATASET_PATH.relative_to(config.PROJECT_ROOT)}")
    print(
        f"Records: {len(frame):,} | Columns: {len(frame.columns)} | "
        f"Recorded failures: {summary.failure_count_yes:,} "
        f"({summary.failure_rate:.2%})"
    )
    print(f"SHA-256: {checksum}")
    print("The file was schema-validated. No synthetic data was created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
