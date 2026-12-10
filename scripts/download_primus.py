"""Download and extract the PrIMuS dataset.

    python scripts/download_primus.py [--output-dir data/primus]
"""

import argparse
import os
import sys
import urllib.request
import tarfile


PRIMUS_URL = "https://grfia.dlsi.ua.es/primus/packages/primusCalvoRizoNextcloud.tgz"


def download_file(url: str, dest: str):
    print(f"Downloading {url}...")
    print(f"  Destination: {dest}")

    def reporthook(count, block_size, total_size):
        percent = min(100, count * block_size * 100 // total_size) if total_size > 0 else 0
        mb_done = count * block_size / (1024 * 1024)
        mb_total = total_size / (1024 * 1024) if total_size > 0 else 0
        sys.stdout.write(f"\r  {percent}% ({mb_done:.1f}/{mb_total:.1f} MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, reporthook)
    print()


def main():
    parser = argparse.ArgumentParser(description='Download PrIMuS dataset')
    parser.add_argument('--output-dir', default='data/primus',
                        help='Output directory for extracted dataset')
    args = parser.parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    if os.path.exists(os.path.join(output_dir, 'package_aa')):
        print(f"PrIMuS dataset already exists in {output_dir}")
        print("Delete it first if you want to re-download.")
        return

    archive_path = os.path.join(output_dir, 'primus.tgz')

    try:
        download_file(PRIMUS_URL, archive_path)
    except Exception as e:
        print(f"\nAutomatic download failed: {e}")
        print("\nPlease download the PrIMuS dataset manually:")
        print("  1. Visit https://grfia.dlsi.ua.es/primus/")
        print("  2. Download the dataset package")
        print(f"  3. Extract to {output_dir}")
        return

    print(f"Extracting to {output_dir}...")
    with tarfile.open(archive_path, 'r:gz') as tar:
        tar.extractall(output_dir)

    os.remove(archive_path)

    count = 0
    for root, dirs, files in os.walk(output_dir):
        if any(f.endswith('.png') for f in files):
            count += 1

    print(f"Done! {count} incipits extracted to {output_dir}")


if __name__ == '__main__':
    main()
