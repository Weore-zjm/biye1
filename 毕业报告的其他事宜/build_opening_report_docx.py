"""按赵士博开题报告模板生成可编辑的 Word 文档。

本脚本在 researchwrite 的 python-docx 导出规范上增加：
1. 沈阳航空航天大学开题报告封面；
2. 单独的“说明”页；
3. 正文页面方框、从 1 开始的页码；
4. 参考文献移动到“一、选题依据”的第 4 节；
5. 中文论文常用的宋体、黑体、首行缩进与固定行距。
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "毕业报告的其他事宜"
SOURCE_MD = OUTPUT_DIR / "开题报告_初稿.md"
FINAL_MD = OUTPUT_DIR / "基于改进域对抗网络的电子鼻漂移补偿方法研究_开题报告.md"
FINAL_DOCX = OUTPUT_DIR / "基于改进域对抗网络的电子鼻漂移补偿方法研究_开题报告.docx"

REPORT_TITLE = "基于改进域对抗网络的电子鼻漂移补偿方法研究"


def reorganize_markdown(source: str) -> str:
    """将参考文献移动到选题依据第4节，并去掉内部提交检查清单。"""
    first = source.index("# 一、选题依据")
    second = source.index("# 二、研究方案")
    third = source.index("# 三、研究基础")
    fourth = source.index("# 四、开题会上专家问题与建议")
    references = source.index("# 主要参考文献")
    checklist = source.index("# 提交前检查清单")

    metadata = source[:first].rstrip()
    part_one = source[first:second].rstrip()
    part_two = source[second:third].rstrip()
    part_three = source[third:fourth].rstrip()
    part_four = source[fourth:references].rstrip()
    refs = source[references + len("# 主要参考文献"):checklist].strip()

    return (
        f"{metadata}\n\n"
        f"{part_one}\n\n"
        f"## 4. 主要参考文献\n\n{refs}\n\n"
        f"{part_two}\n\n{part_three}\n\n{part_four}\n"
    )


def set_run_font(run, chinese="宋体", western="Times New Roman", size=12, bold=None):
    """同时设置中文和西文字体，避免 Word 自动替换字体。"""
    run.font.name = western
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), chinese)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_bottom_border(cell, size="10"):
    """给封面信息的填写区域添加下划线。"""
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "000000")
    borders.append(bottom)


def remove_table_borders(table):
    """移除封面表格边框，仅保留人工设置的填写横线。"""
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = borders.find(qn(f"w:{edge}"))
        if tag is None:
            tag = OxmlElement(f"w:{edge}")
            borders.append(tag)
        tag.set(qn("w:val"), "nil")


def set_repeat_table_layout(table):
    """设置固定表格宽度，降低不同 Word 版本中的版式漂移。"""
    tbl_pr = table._tbl.tblPr
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")


def set_a4(section, top=2.54, bottom=2.54, left=2.54, right=2.54):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(top)
    section.bottom_margin = Cm(bottom)
    section.left_margin = Cm(left)
    section.right_margin = Cm(right)


def set_page_border(section):
    """为正文节添加与模板相近的矩形页面边框。"""
    sect_pr = section._sectPr
    old = sect_pr.find(qn("w:pgBorders"))
    if old is not None:
        sect_pr.remove(old)
    pg_borders = OxmlElement("w:pgBorders")
    pg_borders.set(qn("w:offsetFrom"), "text")
    for side in ("top", "left", "bottom", "right"):
        edge = OxmlElement(f"w:{side}")
        edge.set(qn("w:val"), "single")
        edge.set(qn("w:sz"), "10")
        edge.set(qn("w:space"), "8")
        edge.set(qn("w:color"), "000000")
        pg_borders.append(edge)
    sect_pr.append(pg_borders)


def restart_page_number(section, start=1):
    sect_pr = section._sectPr
    page_number = sect_pr.find(qn("w:pgNumType"))
    if page_number is None:
        page_number = OxmlElement("w:pgNumType")
        sect_pr.append(page_number)
    page_number.set(qn("w:start"), str(start))


def add_page_field(paragraph):
    """插入自动页码域。"""
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instruction, separate, text, end):
        run._r.append(node)
    set_run_font(run, size=9)


def keep_paragraph_together(paragraph, with_next=False):
    p_pr = paragraph._p.get_or_add_pPr()
    keep_lines = OxmlElement("w:keepLines")
    p_pr.append(keep_lines)
    if with_next:
        keep_next = OxmlElement("w:keepNext")
        p_pr.append(keep_next)


def add_center_text(doc, text, size, bold=False, space_before=0, space_after=0, font="宋体"):
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(space_before)
    paragraph.paragraph_format.space_after = Pt(space_after)
    run = paragraph.add_run(text)
    set_run_font(run, chinese=font, size=size, bold=bold)
    return paragraph


def add_cover(doc):
    section = doc.sections[0]
    set_a4(section, top=2.4, bottom=1.8, left=3.6, right=3.6)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)

    add_center_text(doc, "沈阳航空航天大学", 24, bold=True, space_before=52, font="黑体")
    add_center_text(doc, "研 究 生 学 位 论 文 开 题 报 告", 24, space_before=18, space_after=44)

    table = doc.add_table(rows=9, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_repeat_table_layout(table)
    remove_table_borders(table)
    labels = [
        "题    目", "所在学院", "学科、专业", "学生类别", "学生姓名",
        "学    号", "导    师", "副 导 师", "开题报告日期",
    ]
    values = [
        REPORT_TITLE, "", "", "□博士    ☑硕士", "", "", "", "", "",
    ]
    row_heights = [1.35, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    for index, row in enumerate(table.rows):
        row.height = Cm(row_heights[index])
        label_cell, value_cell = row.cells
        # 标签列略加宽，避免“开题报告日期”在 Word 中被拆成两行。
        label_cell.width = Cm(3.8)
        value_cell.width = Cm(8.9)
        label_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        value_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

        label_p = label_cell.paragraphs[0]
        label_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        label_p.paragraph_format.space_after = Pt(0)
        label_run = label_p.add_run(labels[index])
        set_run_font(label_run, size=16)

        value_p = value_cell.paragraphs[0]
        value_p.paragraph_format.space_after = Pt(0)
        value_p.paragraph_format.left_indent = Cm(0.2)
        value_run = value_p.add_run(values[index])
        set_run_font(value_run, size=14 if index == 0 else 16, bold=index in (0, 5))
        set_cell_bottom_border(value_cell)

    add_center_text(doc, "研究生院制", 16, space_before=54)


def add_instruction_page(doc):
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    set_a4(section, top=2.6, bottom=2.4, left=2.8, right=2.8)
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False

    add_center_text(doc, "说    明", 18, bold=True, space_before=10, space_after=26)

    paragraphs = [
        "一、开题报告应包括下列主要内容：",
        "（一）选题依据（为什么做这项研究）",
        "1．课题来源及研究的目的和意义；（课题在理论或实际应用方面的价值）",
        "2．国内外在该方向的研究现状及分析；（课题研究领域在国内外的进展情况及评述，哪些关键问题尚未解决）",
        "3．课题研究的主要思路；（针对上述分析凝练出所要开展的关键问题，提出研究思路）",
        "4．主要参考文献。",
        "（二）研究方案",
        "1．研究目标、研究内容和拟解决的关键问题；（做什么）",
        "2．针对研究内容拟采取的研究方法、技术路线、实验方案及可行性分析；（怎么做）",
        "3．研究进度及研究存在的主要问题和解决方法；（做多长时间）",
        "4．课题的特点（硕士研究生）与创新之处（博士研究生）；（做到什么程度）",
        "5．预期成果；（达到什么目标）。",
        "（三）研究基础；（研究生本人及导师与本课题有关的研究工作基础和已取得的研究成果）",
        "二、对开题报告的要求",
        "原则上研究生的论文题目不超过25字。硕士生的开题报告不少于5000字，博士生的开题报告不少于8000字。阅读的主要参考文献应在20篇以上，其中外文文献应不少于三分之一。研究生应在导师的指导下着重查阅近年内发表的中、外文期刊文章，基础和专业课教材不应作为参考文献。",
        "三、鼓励研究生从入学起就开始学位论文相关的研究工作，博士研究生和硕士研究生开题时间一般应于第三学期内完成。",
        "四、开题报告不合格者，要在2个月内重新做开题报告。如仍不合格，需顺延一年重新开题，学位论文答辩时间同时顺延。如顺延一年仍不合格，勒令其退学。",
        "五、此表不够填写时，可另加附页。",
        "六、开题报告结束后，此表同《硕士学位论文开题报告评议结果》存各二级学院研究生秘书处，以备研究生院及所属学院进行检查。",
    ]
    for text in paragraphs:
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Cm(0.74) if text.startswith(("原则", "三、", "四、", "五、", "六、")) else Cm(0)
        run = p.add_run(text)
        set_run_font(run, size=12)


def add_body_section(doc):
    section = doc.add_section(WD_SECTION.NEW_PAGE)
    set_a4(section, top=2.25, bottom=2.2, left=2.65, right=2.65)
    section.header.is_linked_to_previous = False
    section.footer.is_linked_to_previous = False
    section.header_distance = Cm(0.7)
    section.footer_distance = Cm(0.75)
    set_page_border(section)
    restart_page_number(section, 1)
    footer = section.footer
    footer.paragraphs[0].clear()
    add_page_field(footer.paragraphs[0])
    return section


def clean_inline(text: str) -> str:
    """清除 Markdown 标记并转换少量公式符号。"""
    replacements = {
        "\\times": "×",
        "\\lambda": "λ",
        "\\min": "min",
        "\\max": "max",
        "\\mathcal{L}": "L",
        "\\;": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    text = text.replace("**", "").replace("`", "")
    text = text.replace("_{", "₍").replace("}", "₎")
    return text.strip()


def add_body_heading(doc, text, level):
    if level == 2:
        # 与赵士博模板保持一致：二级栏目使用“1、”而非 Markdown 的“1.”。
        text = re.sub(r"^(\d+)\.\s*", r"\1、", text)
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(6 if level == 1 else 3)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run(clean_inline(text))
    set_run_font(run, chinese="黑体", size=12, bold=True)
    keep_paragraph_together(p, with_next=True)
    return p


def add_body_paragraph(doc, text, indent=True, reference=False, center=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.JUSTIFY
    if reference:
        p.paragraph_format.left_indent = Cm(0.74)
        p.paragraph_format.first_line_indent = Cm(-0.74)
    elif indent:
        p.paragraph_format.first_line_indent = Cm(0.74)
    run = p.add_run(clean_inline(text))
    set_run_font(run, size=12)
    keep_paragraph_together(p)
    return p


def parse_body(doc, markdown: str):
    """把最终 Markdown 的正文部分写入模板化 Word。"""
    body = markdown[markdown.index("# 一、选题依据"):]
    lines = body.splitlines()
    in_code = False
    code_lines: list[str] = []
    in_equation = False
    equation_lines: list[str] = []
    in_references = False
    in_expert_section = False
    bullet_index = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            bullet_index = 0
            continue

        if line.startswith("```"):
            if in_code:
                for code_line in code_lines:
                    add_body_paragraph(doc, code_line, indent=False, center=True)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue

        if line == "$$":
            if in_equation:
                equation = " ".join(equation_lines)
                add_body_paragraph(doc, equation, indent=False, center=True)
                equation_lines = []
                in_equation = False
            else:
                in_equation = True
            continue
        if in_equation:
            equation_lines.append(line)
            continue

        if line.startswith("# "):
            heading = line[2:].strip()
            in_references = False
            in_expert_section = heading.startswith("四、")
            add_body_heading(doc, heading, 1)
            if in_expert_section:
                # 模板要求专家意见页保留空白，不写内部说明。
                blank = doc.add_paragraph()
                blank.paragraph_format.space_after = Pt(420)
            continue

        if line.startswith("## "):
            heading = line[3:].strip()
            in_references = heading.startswith("4. 主要参考文献")
            add_body_heading(doc, heading, 2)
            continue

        if line.startswith("### "):
            add_body_heading(doc, line[4:].strip(), 3)
            continue

        if line.startswith(">"):
            if not in_expert_section:
                add_body_paragraph(doc, line[1:].strip(), indent=True)
            continue

        if in_expert_section:
            continue

        if line.startswith("- ["):
            continue

        if line.startswith("- "):
            bullet_index += 1
            add_body_paragraph(doc, f"（{bullet_index}）{line[2:].strip()}", indent=False)
            continue

        if re.match(r"^\[\d+\]", line):
            add_body_paragraph(doc, line, indent=False, reference=True)
            continue

        add_body_paragraph(doc, line, indent=not in_references, reference=in_references)


def set_document_defaults(doc):
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)

    settings = doc.settings._element
    compatibility = settings.find(qn("w:compat"))
    if compatibility is None:
        compatibility = OxmlElement("w:compat")
        settings.append(compatibility)
    do_not_expand = OxmlElement("w:doNotExpandShiftReturn")
    compatibility.append(do_not_expand)


def add_core_properties(doc):
    props = doc.core_properties
    props.title = REPORT_TITLE
    props.subject = "硕士学位论文开题报告"
    props.keywords = "电子鼻；传感器漂移；域对抗网络；无监督域适应；漂移补偿"
    props.comments = "按赵士博开题报告模板排版的可编辑初稿"


def build():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    source = SOURCE_MD.read_text(encoding="utf-8")
    final_markdown = reorganize_markdown(source)
    FINAL_MD.write_text(final_markdown, encoding="utf-8")

    doc = Document()
    set_document_defaults(doc)
    add_core_properties(doc)
    add_cover(doc)
    add_instruction_page(doc)
    add_body_section(doc)
    parse_body(doc, final_markdown)
    doc.save(FINAL_DOCX)

    print(f"Markdown: {FINAL_MD}")
    print(f"Word: {FINAL_DOCX}")


if __name__ == "__main__":
    build()
