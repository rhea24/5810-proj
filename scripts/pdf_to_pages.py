"""Rasterise a scanned score PDF into page images the page pipeline can read.

    python scripts/pdf_to_pages.py data/scores/rach2/rach2_full_score_1901.pdf --out data/scores/rach2/pages --dpi 200
    python scripts/pdf_to_pages.py score.pdf --out pages --pages 5-20
"""
import argparse
import json
import os
import sys


def parse_range(spec: str, n: int):
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return [p for p in out if 1 <= p <= n]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pdf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--pages", default="", help="1-based page numbers / ranges, e.g. 3-10,12 (default: all)")
    ap.add_argument("--jpeg", action="store_true", help="write JPEG (quality 92) instead of PNG")
    args = ap.parse_args()
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(args.pdf)
    n = len(doc)
    pages = parse_range(args.pages, n)
    os.makedirs(args.out, exist_ok=True)
    index = {"pdf": os.path.abspath(args.pdf), "n_pages_in_pdf": n, "dpi": args.dpi, "pages": []}
    for p in pages:
        page = doc[p - 1]
        w_pt, h_pt = page.get_size()
        bitmap = page.render(scale=args.dpi / 72.0, grayscale=True)
        img = bitmap.to_pil()
        fn = os.path.join(args.out, f"p{p:03d}." + ("jpg" if args.jpeg else "png"))
        if args.jpeg:
            img.convert("L").save(fn, quality=92)
        else:
            img.convert("L").save(fn, optimize=True)
        index["pages"].append({"page": p, "file": os.path.basename(fn), "width": img.width, "height": img.height,
                               "pt": [w_pt, h_pt]})
        print(f"page {p:3d}/{n}: {img.width}x{img.height} -> {fn}")
    with open(os.path.join(args.out, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print(f"wrote {len(pages)} pages to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
