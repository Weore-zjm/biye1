"""用Pandoc导出带可编辑Word公式的研究报告，并设置中文文档样式。"""

from pathlib import Path
import json
import shutil
import subprocess
import zipfile
from lxml import etree
from docx import Document
from docx.shared import Cm, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "电子鼻漂移补偿_论文损失分析与定制方案.md"
OUTPUT = BASE / "电子鼻漂移补偿_论文损失分析与定制方案.docx"


def font(style, size, east_asia="宋体"):
    """设置中英文字体和字号。"""
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), east_asia)


def main():
    """先生成Office Math公式，再做中文样式处理与结构检查。"""
    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise RuntimeError("需要本机Pandoc；不把公式降级为不可编辑图片。")
    subprocess.run([pandoc, str(SOURCE), "--from=markdown+tex_math_dollars", "--to=docx",
                    "--standalone", "--output", str(OUTPUT)], check=True)
    document = Document(OUTPUT)
    for section in document.sections:
        section.page_width, section.page_height = Cm(21), Cm(29.7)
        section.top_margin, section.bottom_margin = Cm(2.3), Cm(2.2)
        section.left_margin, section.right_margin = Cm(2.4), Cm(2.4)
        header = section.header.paragraphs[0]
        header.text = "电子鼻漂移补偿：损失函数分析与定制方案"
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        for run in header.runs:
            run.font.size = Pt(9)
        footer = section.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple")
        field.set(qn("w:instr"), "PAGE")
        field_run = OxmlElement("w:r")
        field_text = OxmlElement("w:t")
        field_text.text = "1"
        field_run.append(field_text)
        field.append(field_run)
        footer._p.append(field)
    font(document.styles["Normal"], 11)
    document.styles["Normal"].paragraph_format.line_spacing = 1.35
    document.styles["Normal"].paragraph_format.space_after = Pt(5)
    for name, size in [("Title", 20), ("Subtitle", 12), ("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 11)]:
        # 按实际样式名称查找，避免Pandoc与python-docx内置别名映射不一致。
        style = next(s for s in document.styles if s.name == name)
        font(style, size, "黑体")
        style.paragraph_format.keep_with_next = True
    for paragraph in document.paragraphs:
        if paragraph.style.name in ("Normal", "Body Text", "First Paragraph"):
            paragraph.paragraph_format.first_line_indent = Cm(0.65)
        # 公式用Office Math结构，保持左对齐，降低长公式的右侧溢出风险。
        if paragraph._p.findall(".//" + qn("m:oMath")):
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.left_indent = Cm(0)
            paragraph.paragraph_format.right_indent = Cm(0)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for table in document.tables:
        table.autofit = True
        grid = next((s for s in document.styles if s.style_id == "TableGrid"), None)
        if grid is None:
            grid = document.styles.add_style("Table Grid", WD_STYLE_TYPE.TABLE)
        table.style = grid
        borders = OxmlElement("w:tblBorders")
        for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement("w:" + side)
            border.set(qn("w:val"), "single")
            border.set(qn("w:sz"), "4")
            border.set(qn("w:color"), "B7C4D1")
            borders.append(border)
        table._tbl.tblPr.append(borders)
        # 表头跨页重复，行保持完整；不将整张大表强行绑在同一页。
        repeat = OxmlElement("w:tblHeader")
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in table.rows:
            keep = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(keep)
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.first_line_indent = Cm(0)
                    paragraph.paragraph_format.space_after = Pt(3)
                    paragraph.paragraph_format.line_spacing = 1.1
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
                        run.font.name = "Times New Roman"
                        run._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")
        for cell in table.rows[0].cells:
            # 表头与第一条数据保持相邻，避免页底只留下孤立表头。
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "E8EFF5")
            cell._tc.get_or_add_tcPr().append(shade)
    document.core_properties.title = "电子鼻漂移补偿：论文损失分析与定制方案"
    document.core_properties.subject = "UCI与Twin固定数据集的候选损失设计，待实验验证"
    document.core_properties.comments = "包含可编辑Office Math公式；不宣称候选算法已验证或已证明原创。"
    document.save(OUTPUT)
    with zipfile.ZipFile(OUTPUT) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))
        ns = {"m": "http://schemas.openxmlformats.org/officeDocument/2006/math",
              "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        equations = root.xpath("count(//m:oMath)", namespaces=ns)
        texts = root.xpath("//w:t/text()", namespaces=ns)
        formula_fallback = [t for t in texts if "could not convert" in t.lower()]
        if equations < 30 or formula_fallback:
            raise AssertionError("公式导出异常，请检查Pandoc诊断。")
    audit = {"Word文件": OUTPUT.name, "可编辑公式数": int(equations), "表格数": len(document.tables),
             "段落数": len(document.paragraphs), "公式回退错误": formula_fallback,
             "版式检查边界": "完成OOXML结构、字体与表格检查；分页及长公式仍需渲染检查。"}
    (BASE / "Word结构验收.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
