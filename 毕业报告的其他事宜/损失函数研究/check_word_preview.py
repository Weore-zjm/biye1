"""渲染Word导出的PDF，检查正文越界并保存分页预览。"""

from pathlib import Path
import json
import pymupdf as fitz
from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parent


def main():
    """结构检查不能替代目视核验，预览图片供人工检查。"""
    document = fitz.open(BASE / "电子鼻漂移补偿_论文损失分析与定制方案.pdf")
    preview = BASE / "版式核验"
    preview.mkdir(exist_ok=True)
    outside = []
    thumbnails = []
    for index, page in enumerate(document):
        # 正文不应超出纸张；靠近页边但仍在纸内的内容另作目视检查。
        for line in page.get_text("dict")["blocks"]:
            if "lines" not in line:
                continue
            for row in line["lines"]:
                for span in row["spans"]:
                    box = fitz.Rect(span["bbox"])
                    if box.x0 < 0 or box.y0 < 0 or box.x1 > page.rect.width + 1 or box.y1 > page.rect.height + 1:
                        outside.append({"页": index + 1, "内容": span["text"], "bbox": list(box)})
        image = Image.frombytes("RGB", [page.get_pixmap().width, page.get_pixmap().height], page.get_pixmap().samples)
        image.thumbnail((238, 337))
        tile = Image.new("RGB", (254, 363), "#eeeeee")
        tile.paste(image, (8, 20))
        ImageDraw.Draw(tile).text((8, 3), f"Page {index + 1}", fill="black")
        thumbnails.append(tile)
        # 每页另存正常分辨率，便于检查公式和表格。
        page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(preview / f"page_{index + 1:02d}.png")
    for start in range(0, len(thumbnails), 12):
        montage = Image.new("RGB", (254 * 4, 363 * 3), "white")
        for offset, tile in enumerate(thumbnails[start:start + 12]):
            montage.paste(tile, ((offset % 4) * 254, (offset // 4) * 363))
        montage.save(preview / f"montage_{start // 12 + 1}.png")
    record = {"PDF页数": len(document), "纸张越界文字": outside,
              "提示": "文字边界是自动检查；公式、表格和分页还须目视检查预览图。"}
    (BASE / "PDF版式验收.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
