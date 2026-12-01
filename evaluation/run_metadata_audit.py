"""Check the stored chunk metadata against what is printed in the PDF.

The question sets only touch a few pages, so an extraction error on any other
page goes unnoticed (all four source lines on page 11 were lost and no question
asked about them). This audit reads the ground truth straight from the PDF text
with PyMuPDF, independently of src/documents/structure.py, and checks every
figure, table and box, plus the noise that must not be stored.

    python evaluation/run_metadata_audit.py                    # fresh structured chunks
    python evaluation/run_metadata_audit.py --chunks storage/eval/D_filters/metadata.json
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import split_documents  # noqa: E402
from src.documents import load_pdf  # noqa: E402

FIGURE_LABEL = re.compile(r"^HÌNH\s+(B?\d+(?:\.\d+)?)\s*(?::.*)?$")
TABLE_LABEL = re.compile(r"^Bảng\s+(\d+)\.")
BOX_LABEL = re.compile(r"^HỘP\s+(\d+)\s*$")
FIGURE_CITATION = re.compile(r"\(Hình\s+(B?\d+(?:\.\d+)?)")
TOC_LEADER = re.compile(r"\.{6,}")
NOISE = {
    "dấu chìm": "Public Disclosure Authorized",
    "header": "Cập nhật Tình hình Kinh tế Việt Nam • Tháng",
}


def pdf_ground_truth(pdf_path: Path) -> dict[str, Any]:
    """Figure, table and box labels and source lines, read line by line from the PDF."""
    figures: dict[str, int] = {}
    tables: dict[str, int] = {}
    boxes: dict[str, int] = {}
    sources_per_page: Counter[int] = Counter()
    chart_sources: set[tuple[int, str]] = set()  # small "Nguồn:" lines under charts and tables
    chart_images: dict[int, int] = {}
    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text()
            if TOC_LEADER.search(text):  # table of contents and list of figures
                continue
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    content = "".join(span["text"] for span in line["spans"]).strip()
                    size = max((span["size"] for span in line["spans"]), default=0)
                    if match := FIGURE_LABEL.match(content):
                        figures[match.group(1)] = page_number
                    elif (match := TABLE_LABEL.match(content)) and "Bold" in line["spans"][0]["font"]:
                        tables[match.group(1)] = page_number
                    elif match := BOX_LABEL.match(content):
                        boxes[match.group(1)] = page_number
                    elif content.lower().startswith("nguồn") and size <= 8.5:
                        sources_per_page[page_number] += 1
                        chart_sources.add((page_number, re.sub(r"\s+", " ", content)))
            # Chart images; label decorations and icons are about 12 pt high.
            chart_images[page_number] = sum(
                1 for info in page.get_image_info() if info["bbox"][3] - info["bbox"][1] >= 30
            )
    return {
        "figures": figures,
        "tables": tables,
        "boxes": boxes,
        "sources_per_page": sources_per_page,
        "chart_sources": chart_sources,
        "chart_images": chart_images,
    }


def audit(chunks: list[dict[str, Any]], truth: dict[str, Any]) -> tuple[list[tuple[str, int, int, list[str]]], dict]:
    """Return rows (check, passed, total, failures) and per-figure details."""
    rows: list[tuple[str, int, int, list[str]]] = []

    def check(name: str, items: list[str], ok: dict[str, bool]) -> None:
        failures = [item for item in items if not ok[item]]
        rows.append((name, len(items) - len(failures), len(items), failures))

    figure_chunks = {str(c.get("figure_no")): c for c in chunks if c.get("element_type") == "figure"}
    table_chunks = {str(c.get("table_no")): c for c in chunks if c.get("element_type") == "table"}
    figures = sorted(truth["figures"], key=lambda n: (n.startswith("B"), float(n.lstrip("B"))))

    figures_per_page = Counter(truth["figures"].values())
    check("Hình có chunk riêng", figures, {n: n in figure_chunks for n in figures})
    check(
        "Hình nằm đúng trang",
        figures,
        {n: n in figure_chunks and int(figure_chunks[n]["page"]) == truth["figures"][n] for n in figures},
    )
    # Every figure page in this report prints one source line per chart.
    with_source = [n for n in figures if truth["sources_per_page"][truth["figures"][n]] >= figures_per_page[truth["figures"][n]]]
    check("Hình có data_source", with_source, {n: bool(figure_chunks.get(n, {}).get("data_source")) for n in with_source})
    # Hình B1.1 has two chart panels, so a figure may own several images, but never another figure's.
    owners_of_image: defaultdict[str, set[str]] = defaultdict(set)
    for n, c in figure_chunks.items():
        for ref in c.get("image_refs") or []:
            owners_of_image[ref["image_path"]].add(n)
    check(
        "Hình có ảnh, không dùng chung ảnh",
        figures,
        {
            n: bool(refs := figure_chunks.get(n, {}).get("image_refs"))
            and all(owners_of_image[ref["image_path"]] == {n} for ref in refs)
            for n in figures
        },
    )
    # Only figures the body text cites can carry a citing sentence (Hình 52 is cited nowhere).
    cited = {n for c in chunks if c.get("element_type") == "body" for n in FIGURE_CITATION.findall(c["text"])}
    figure_pages = sorted(set(truth["figures"].values()))
    assigned: Counter[int] = Counter()
    for c in figure_chunks.values():
        assigned[int(c["page"])] += len(c.get("image_refs") or [])
    check(
        "Mọi ảnh biểu đồ trên trang được gán cho hình",
        [f"p{p}" for p in figure_pages],
        {f"p{p}": assigned[p] >= truth["chart_images"].get(p, 0) for p in figure_pages},
    )
    check(
        "Hình được trích dẫn có câu bình luận",
        [n for n in figures if n in cited],
        {n: "Nội dung liên quan:" in figure_chunks.get(n, {}).get("text", "") for n in figures},
    )

    tables = sorted(truth["tables"], key=int)
    check("Bảng có chunk riêng", tables, {n: n in table_chunks for n in tables})
    check("Bảng có data_source", tables, {n: bool(table_chunks.get(n, {}).get("data_source")) for n in tables})

    boxes = sorted(truth["boxes"], key=int)
    box_pages = {c.get("box_id"): set() for c in chunks if c.get("box_id")}
    for c in chunks:
        if c.get("box_id"):
            box_pages[c["box_id"]].add(int(c["page"]))
    check("Hộp được gán box_id", boxes, {n: truth["boxes"][n] in box_pages.get(n, set()) for n in boxes})

    # A body chunk citing "(Hình n)" must list n in figure_refs, so the figure filter finds it.
    citing = [c for c in chunks if c.get("element_type") == "body" and FIGURE_CITATION.search(c["text"])]
    keys = [f"p{c['page']}#{c['page_chunk_index']}" for c in citing]
    check(
        "Đoạn văn trích dẫn hình có figure_refs",
        keys,
        {
            key: set(FIGURE_CITATION.findall(c["text"])) <= set(c.get("figure_refs") or [])
            for key, c in zip(keys, citing)
        },
    )

    # Chart source lines belong to their figure, not to the paragraphs. A body
    # citation in body-size type ("Nguồn: VN2045 …" in Hộp 1) is text and may stay.
    bodies = [c for c in chunks if c.get("element_type") == "body"]
    body_keys = [f"p{c['page']}#{c['page_chunk_index']}" for c in bodies]
    check(
        "Đoạn văn không lẫn nguồn của biểu đồ",
        body_keys,
        {
            k: not any(
                (int(c["page"]), re.sub(r"\s+", " ", line.strip())) in truth["chart_sources"]
                for line in c["text"].splitlines()
            )
            for k, c in zip(body_keys, bodies)
        },
    )

    all_chunks = [f"p{c['page']}#{c['page_chunk_index']}" for c in chunks]
    for label, marker in NOISE.items():
        check(f"Không chứa {label}", all_chunks, {k: marker not in c["text"] for k, c in zip(all_chunks, chunks)})
    check("Không chứa mục lục", all_chunks, {k: not TOC_LEADER.search(c["text"]) for k, c in zip(all_chunks, chunks)})

    by_type = Counter(c.get("element_type") for c in chunks)
    coverage = {
        field: sum(bool(c.get(field)) for c in chunks)
        for field in ("heading_path", "context_header", "figure_refs", "data_source", "time_periods", "value_types", "box_id", "image_refs")
    }
    return rows, {"chunks": len(chunks), "by_type": dict(by_type), "field_coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=str(PROJECT_ROOT / "data" / "KinhteVN.pdf"))
    parser.add_argument("--chunks", help="metadata.json of a built index; default: build structured chunks now")
    parser.add_argument("--output", help="write the report as JSON")
    args = parser.parse_args()

    if args.chunks:
        chunks = json.loads(Path(args.chunks).read_text(encoding="utf-8"))
    else:
        pages = load_pdf(args.pdf, document_model="structured")
        chunks = [dict(chunk) for chunk in split_documents(pages, chunk_size=300, chunk_overlap=50)]
    truth = pdf_ground_truth(Path(args.pdf))
    rows, summary = audit(chunks, truth)

    print(f"Ground truth: {len(truth['figures'])} hình, {len(truth['tables'])} bảng, {len(truth['boxes'])} hộp")
    print(f"Chunks: {summary['chunks']} {summary['by_type']}")
    print(f"{'Kiểm tra':42} {'Đạt':>9}  Lỗi")
    for name, passed, total, failures in rows:
        print(f"{name:42} {passed:>4}/{total:<4}  {', '.join(failures[:20])}")
    print("Số chunk có trường:", summary["field_coverage"])
    if args.output:
        report = {"summary": summary, "checks": [dict(zip(("check", "passed", "total", "failures"), row)) for row in rows]}
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
