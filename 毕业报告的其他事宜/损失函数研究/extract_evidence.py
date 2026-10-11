"""提取本地论文原文，保留一基 PDF 页码，便于核验损失公式。"""

from pathlib import Path
import argparse
import json
import pymupdf as fitz

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "原文核验"


def main():
    """保留原论文文件，另存可检索文本与索引。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", help="文件名中唯一匹配的文字")
    parser.add_argument("--pages", nargs="+", type=int, help="一基 PDF 页码")
    parser.add_argument("--render", action="store_true", help="同时渲染指定原文页")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.paper:
        matches = [p for p in (ROOT / "论文").rglob("*.pdf") if args.paper in p.name]
        if len(matches) != 1:
            raise ValueError(f"匹配 {len(matches)} 个文件，需要唯一匹配")
        with fitz.open(matches[0]) as document:
            for number in args.pages or [1]:
                page = document[number - 1]
                print(f"\n=== {matches[0].stem}: PDF 第 {number} 页 ===\n")
                print(page.get_text(sort=True))
                if args.render:
                    page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).save(OUT / f"{matches[0].stem}_p{number}.png")
        return
    records = []
    for path in sorted((ROOT / "论文").rglob("*.pdf")):
        with fitz.open(path) as document:
            pages = [f"\n\n=== PDF 第 {i + 1} 页 ===\n{page.get_text(sort=True)}"
                     for i, page in enumerate(document)]
            target = OUT / (path.stem + ".txt")
            target.write_text("".join(pages), encoding="utf-8")
            records.append({"文件": str(path.relative_to(ROOT)), "页数": len(document),
                            "提取文本": target.name})
    (OUT / "索引.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已提取 {len(records)} 篇论文，未修改原始 PDF。")


if __name__ == "__main__":
    main()
