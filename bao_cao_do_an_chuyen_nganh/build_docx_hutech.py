"""Xuất toàn bộ báo cáo Đồ án Chuyên ngành (4 tệp Markdown) thành tệp Word (.docx)
bám sát 100% định dạng file mẫu HUTECH gốc (`_template_mau_hutech.docx`).

Đã chuẩn hóa triệt để:
- Khung viền trang bìa màu ĐEN nét đậm-mảnh (`thinThickSmallGap` / `thickThinSmallGap`, sz=24, color=auto) y hệt file mẫu gốc.
- Nhúng trực tiếp ảnh Logo HUTECH gốc (`image1.jpeg` 317x104) trích xuất từ file mẫu vào cả Bìa chính và Bìa phụ.
- Số trang đặt ở DƯỚI (Footer canh giữa), Header để trống:
  + Section 1 (Bìa chính + Bìa phụ): KHÔNG đánh số trang.
  + Section 2 (Lời cảm ơn -> Mục lục): Số La Mã nhỏ (i, ii, iii...) ở giữa Footer.
  + Section 3 (Lời mở đầu -> Kết luận): Số Ả Rập (1, 2, 3...) ở giữa Footer.
  + Section 4 (Tài liệu tham khảo + Phụ lục): KHÔNG đánh số trang.
- Mục lục và Danh mục bảng/hình dùng Right Tab Stop + Dot Leader (canh trái, không bị giãn chữ vỡ dòng).
- Chữ đen chuẩn học thuật; các thẻ [CHÈN HÌNH...] / [CHÈN SỐ LIỆU] tô đỏ đóng khung để nhóm dễ tìm bổ sung.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import List
from xml.sax.saxutils import escape


BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DOCX = BASE_DIR / "_template_mau_hutech.docx"
LOGO_CACHE = BASE_DIR / "logo_hutech.jpeg"
OUT_DOCX = BASE_DIR / "DACN_VietReceipt_AI_Nhom_Luan_Hoa_Trung_23DTHB3.docx"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"

# Kích thước chuẩn A4 & lề y hệt file mẫu HUTECH (twips)
A4_W = 11907
A4_H = 16840
M_TOP = 1134
M_BOT = 1134
M_LEFT = 1701
M_RIGHT = 1134
M_HDR = 720
M_FTR = 720
CONTENT_W = A4_W - M_LEFT - M_RIGHT  # 9072 twips


def _extract_logo_bytes() -> bytes:
    if LOGO_CACHE.is_file():
        return LOGO_CACHE.read_bytes()
    if TEMPLATE_DOCX.is_file():
        with zipfile.ZipFile(TEMPLATE_DOCX, "r") as zf:
            data = zf.read("word/media/image1.jpeg")
            LOGO_CACHE.write_bytes(data)
            return data
    raise FileNotFoundError("Không tìm thấy logo HUTECH trong _template_mau_hutech.docx hoặc logo_hutech.jpeg")


def _rpr(sz_pt: float = 13, bold: bool = False, italic: bool = False, color: str = "000000", font: str = "Times New Roman") -> str:
    sz = int(round(sz_pt * 2))
    parts = [
        f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}" w:eastAsia="{font}"/>',
        f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>',
    ]
    if bold:
        parts.append("<w:b/><w:bCs/>")
    if italic:
        parts.append("<w:i/><w:iCs/>")
    if color and color != "000000":
        parts.append(f'<w:color w:val="{color}"/>')
    return f"<w:rPr>{''.join(parts)}</w:rPr>"


def _logo_drawing_xml(rid: str = "rIdLogo", doc_pr_id: int = 1) -> str:
    """Nhúng ảnh Logo HUTECH gốc (317x104) với kích thước 4.35cm x 1.43cm y hệt file mẫu."""
    cx = 1566000  # ~4.35 cm (EMU)
    cy = 513800   # ~1.43 cm (EMU)
    return (
        f'<w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0" xmlns:wp="{WP_NS}">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_pr_id}" name="Logo HUTECH {doc_pr_id}"/>'
        f'<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="{A_NS}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic xmlns:a="{A_NS}">'
        f'<a:graphicData uri="{PIC_NS}">'
        f'<pic:pic xmlns:pic="{PIC_NS}">'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_pr_id}" name="logo_hutech.jpeg"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        f'</pic:pic>'
        f'</a:graphicData></a:graphic>'
        f'</wp:inline></w:drawing></w:r>'
    )


def _runs_from_inline_md(text: str, sz_pt: float = 13, base_bold: bool = False, base_italic: bool = False, base_color: str = "000000") -> str:
    token_re = re.compile(r"(\[CHÈN[^\]]+\]|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    out: List[str] = []
    for m in token_re.finditer(text):
        if m.start() > pos:
            plain = text[pos : m.start()]
            out.append(f'<w:r>{_rpr(sz_pt, base_bold, base_italic, base_color)}<w:t xml:space="preserve">{escape(plain)}</w:t></w:r>')
        tok = m.group(0)
        if tok.startswith("[CHÈN"):
            out.append(f'<w:r>{_rpr(sz_pt, True, True, "B91C1C")}<w:t xml:space="preserve">{escape(tok)}</w:t></w:r>')
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            out.append(f'<w:r>{_rpr(sz_pt, True, base_italic, base_color)}<w:t xml:space="preserve">{escape(inner)}</w:t></w:r>')
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            out.append(f'<w:r>{_rpr(sz_pt, base_bold, True, base_color)}<w:t xml:space="preserve">{escape(inner)}</w:t></w:r>')
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            if inner.startswith("[CHÈN"):
                out.append(f'<w:r>{_rpr(sz_pt, True, True, "B91C1C")}<w:t xml:space="preserve">{escape(inner)}</w:t></w:r>')
            else:
                out.append(f'<w:r>{_rpr(sz_pt - 0.5, base_bold, base_italic, base_color)}<w:t xml:space="preserve">{escape(inner)}</w:t></w:r>')
        pos = m.end()
    if pos < len(text):
        plain = text[pos:]
        out.append(f'<w:r>{_rpr(sz_pt, base_bold, base_italic, base_color)}<w:t xml:space="preserve">{escape(plain)}</w:t></w:r>')
    if not out:
        out.append(f'<w:r>{_rpr(sz_pt, base_bold, base_italic, base_color)}<w:t></w:t></w:r>')
    return "".join(out)


def _para(
    text: str,
    align: str = "both",
    first_indent: int = 567,
    left_indent: int = 0,
    space_before: int = 0,
    space_after: int = 120,
    line: int = 360,
    sz_pt: float = 13,
    bold: bool = False,
    italic: bool = False,
    color: str = "000000",
    page_break_before: bool = False,
    style: str = "",
    border_box: bool = False,
    font: str = "Times New Roman",
    raw_plain: bool = False,
) -> str:
    ppr_parts: List[str] = []
    if style:
        ppr_parts.append(f'<w:pStyle w:val="{style}"/>')
    if page_break_before:
        ppr_parts.append("<w:pageBreakBefore/>")
    if border_box:
        ppr_parts.append(
            '<w:pBdr>'
            '<w:top w:val="dashed" w:sz="6" w:space="6" w:color="B91C1C"/>'
            '<w:left w:val="dashed" w:sz="6" w:space="8" w:color="B91C1C"/>'
            '<w:bottom w:val="dashed" w:sz="6" w:space="6" w:color="B91C1C"/>'
            '<w:right w:val="dashed" w:sz="6" w:space="8" w:color="B91C1C"/>'
            '</w:pBdr>'
            '<w:shd w:val="clear" w:color="auto" w:fill="FEF2F2"/>'
        )
    ppr_parts.append(f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>')
    ind_attrs: List[str] = []
    if left_indent:
        ind_attrs.append(f'w:left="{left_indent}"')
    if first_indent:
        ind_attrs.append(f'w:firstLine="{first_indent}"')
    if ind_attrs:
        ppr_parts.append(f'<w:ind {" ".join(ind_attrs)}/>')
    ppr_parts.append(f'<w:jc w:val="{align}"/>')

    if raw_plain:
        runs = f'<w:r>{_rpr(sz_pt, bold, italic, color, font=font)}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'
    else:
        runs = _runs_from_inline_md(text, sz_pt=sz_pt, base_bold=bold, base_italic=italic, base_color=color)
    return f"<w:p><w:pPr>{''.join(ppr_parts)}</w:pPr>{runs}</w:p>"


def _toc_leader_para(label: str, page_str: str = "", left_indent: int = 0, bold: bool = False) -> str:
    """Dòng Mục lục / Danh mục bảng hình dùng Right Tab Stop + Dot Leader thẳng tắp 1 dòng."""
    ppr = (
        "<w:pPr>"
        f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{CONTENT_W}"/></w:tabs>'
        '<w:spacing w:before="0" w:after="80" w:line="300" w:lineRule="auto"/>'
        + (f'<w:ind w:left="{left_indent}"/>' if left_indent else "")
        + '<w:jc w:val="left"/>'
        "</w:pPr>"
    )
    label_runs = _runs_from_inline_md(label, sz_pt=13, base_bold=bold)
    if page_str:
        tab_run = f'<w:r>{_rpr(13, bold)}<w:tab/><w:t>{escape(page_str)}</w:t></w:r>'
        return f"<w:p>{ppr}{label_runs}{tab_run}</w:p>"
    return f"<w:p>{ppr}{label_runs}</w:p>"


def _sect_break_para(sect_pr_xml: str) -> str:
    return f"<w:p><w:pPr>{sect_pr_xml}</w:pPr></w:p>"


def _make_sect_pr(footer_rid: str = "rIdFtrEmpty", num_fmt: str = "", start_num: int = 0, cover_border: bool = False) -> str:
    parts: List[str] = [
        '<w:headerReference w:type="default" r:id="rIdHdrEmpty"/>',
        f'<w:footerReference w:type="default" r:id="{footer_rid}"/>',
        f'<w:pgSz w:w="{A4_W}" w:h="{A4_H}" w:code="9"/>',
        f'<w:pgMar w:top="{M_TOP}" w:right="{M_RIGHT}" w:bottom="{M_BOT}" w:left="{M_LEFT}" w:header="{M_HDR}" w:footer="{M_FTR}" w:gutter="0"/>',
    ]
    if cover_border:
        # Khung viền ĐEN nét đậm-mảnh chính xác 100% từ file mẫu HUTECH gốc
        parts.append(
            '<w:pgBorders>'
            '<w:top w:val="thinThickSmallGap" w:sz="24" w:space="1" w:color="auto"/>'
            '<w:left w:val="thinThickSmallGap" w:sz="24" w:space="4" w:color="auto"/>'
            '<w:bottom w:val="thickThinSmallGap" w:sz="24" w:space="1" w:color="auto"/>'
            '<w:right w:val="thickThinSmallGap" w:sz="24" w:space="4" w:color="auto"/>'
            '</w:pgBorders>'
        )
    if num_fmt:
        start_attr = f' w:start="{start_num}"' if start_num > 0 else ""
        parts.append(f'<w:pgNumType w:fmt="{num_fmt}"{start_attr}/>')
    parts.append('<w:cols w:space="720"/><w:docGrid w:linePitch="360"/>')
    return f"<w:sectPr>{''.join(parts)}</w:sectPr>"


def _build_table(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    col_w = CONTENT_W // max(1, ncols)

    tbl_pr = (
        '<w:tblPr>'
        f'<w:tblW w:w="{CONTENT_W}" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="808080"/>'
        '</w:tblBorders>'
        '<w:tblCellMar>'
        '<w:top w:w="70" w:type="dxa"/><w:left w:w="100" w:type="dxa"/>'
        '<w:bottom w:w="70" w:type="dxa"/><w:right w:w="100" w:type="dxa"/>'
        '</w:tblCellMar>'
        '</w:tblPr>'
    )
    grid = "<w:tblGrid>" + "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in range(ncols)) + "</w:tblGrid>"

    tr_xmls: List[str] = []
    for r_idx, row in enumerate(rows):
        padded = row + [""] * (ncols - len(row))
        tcs: List[str] = []
        for cell in padded:
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if r_idx == 0 else ""
            tc_pr = f'<w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/></w:tcPr>'
            p = _para(
                cell.strip(),
                align="center" if r_idx == 0 else "left",
                first_indent=0,
                space_before=20,
                space_after=20,
                line=276,
                sz_pt=12,
                bold=(r_idx == 0),
            )
            tcs.append(f"<w:tc>{tc_pr}{p}</w:tc>")
        tr_pr = "<w:trPr><w:tblHeader/></w:trPr>" if r_idx == 0 else ""
        tr_xmls.append(f"<w:tr>{tr_pr}{''.join(tcs)}</w:tr>")
    return f"<w:tbl>{tbl_pr}{grid}{''.join(tr_xmls)}</w:tbl>"


def _build_cover_page(page_break_before: bool = False, logo_id: int = 1) -> List[str]:
    """Tạo 1 trang bìa đúng chuẩn file mẫu HUTECH: Logo HUTECH gốc + Chữ đen + Khung viền đen."""
    elems: List[str] = []
    if page_break_before:
        elems.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    c1, c2 = 2800, CONTENT_W - 2800
    logo_para = f'<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="0"/></w:pPr>{_logo_drawing_xml("rIdLogo", logo_id)}</w:p>'
    tbl = (
        '<w:tbl>'
        f'<w:tblPr><w:tblW w:w="{CONTENT_W}" w:type="dxa"/><w:tblBorders>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
        f'<w:tblGrid><w:gridCol w:w="{c1}"/><w:gridCol w:w="{c2}"/></w:tblGrid>'
        '<w:tr>'
        f'<w:tc><w:tcPr><w:tcW w:w="{c1}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{logo_para}</w:tc>'
        f'<w:tc><w:tcPr><w:tcW w:w="{c2}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
        + _para("BỘ GIÁO DỤC VÀ ĐÀO TẠO", align="center", first_indent=0, space_before=0, space_after=40, line=260, sz_pt=13, bold=False)
        + _para("TRƯỜNG ĐẠI HỌC CÔNG NGHỆ TP. HỒ CHÍ MINH", align="center", first_indent=0, space_before=0, space_after=0, line=260, sz_pt=13, bold=True)
        + '</w:tc>'
        '</w:tr></w:tbl>'
    )
    elems.append(tbl)
    elems.append(_para("ĐỒ ÁN CHUYÊN NGÀNH", align="center", first_indent=0, space_before=950, space_after=240, sz_pt=18, bold=True, color="000000"))
    elems.append(
        _para(
            "ỨNG DỤNG OCR KẾT HỢP MÔ HÌNH NGÔN NGỮ LỚN ĐỂ TRÍCH XUẤT THÔNG TIN TRÊN ẢNH HÓA ĐƠN BÁN LẺ VIỆT NAM",
            align="center",
            first_indent=0,
            space_before=120,
            space_after=950,
            line=360,
            sz_pt=16,
            bold=True,
            color="000000",
        )
    )
    elems.append(_para("**Ngành:** CÔNG NGHỆ THÔNG TIN", align="left", first_indent=0, left_indent=1134, space_after=120, sz_pt=13))
    elems.append(_para("**Chuyên ngành:** CÔNG NGHỆ PHẦN MỀM", align="left", first_indent=0, left_indent=1134, space_after=360, sz_pt=13))
    elems.append(_para("**Giảng viên hướng dẫn:** ThS. Nguyễn Hữu Trung", align="left", first_indent=0, left_indent=1134, space_after=240, sz_pt=13))
    elems.append(_para("**Sinh viên thực hiện:**", align="left", first_indent=0, left_indent=1134, space_after=100, sz_pt=13))

    # Căn thẳng cột tên sinh viên và MSSV bằng Tab Stop
    for sv_name, mssv in [
        ("Nguyễn Minh Luân", "2380601293"),
        ("Đặng Thanh Hòa", "2380614931"),
        ("Nguyễn Thành Trung", "2380602370"),
    ]:
        ppr = (
            '<w:pPr>'
            '<w:tabs><w:tab w:val="left" w:pos="5100"/></w:tabs>'
            '<w:spacing w:before="0" w:after="80" w:line="300" w:lineRule="auto"/>'
            '<w:ind w:left="1450"/><w:jc w:val="left"/>'
            '</w:pPr>'
        )
        elems.append(
            f'<w:p>{ppr}'
            f'<w:r>{_rpr(13)}<w:t xml:space="preserve">{escape(sv_name)}</w:t></w:r>'
            f'<w:r>{_rpr(13)}<w:tab/><w:t>MSSV: {mssv}</w:t></w:r>'
            '</w:p>'
        )

    elems.append(_para("**Lớp:** 23DTHB3", align="left", first_indent=0, left_indent=1134, space_before=120, space_after=1150, sz_pt=13))
    elems.append(_para("TP. Hồ Chí Minh, năm học 2026 – 2027", align="center", first_indent=0, space_before=200, space_after=0, sz_pt=13, bold=True))
    return elems


def _parse_markdown_blocks(md_text: str) -> List[str]:
    lines = md_text.splitlines()
    elems: List[str] = []
    i = 0
    in_code = False
    code_buf: List[str] = []
    current_major = ""

    while i < len(lines):
        raw = lines[i]
        stripped = raw.strip()

        if stripped.startswith("```"):
            if in_code:
                for cl in code_buf:
                    elems.append(_para(cl, align="left", first_indent=0, left_indent=280, space_before=0, space_after=20, line=240, sz_pt=10.5, font="Consolas", raw_plain=True))
                code_buf = []
                in_code = False
            else:
                in_code = True
                code_buf = []
            i += 1
            continue

        if in_code:
            code_buf.append(raw)
            i += 1
            continue

        if not stripped or stripped == "---" or stripped.startswith("> ") or stripped == "<br>":
            i += 1
            continue

        # Bảng Markdown
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_rows: List[List[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|") and lines[i].strip().endswith("|"):
                row_str = lines[i].strip().strip("|")
                cells = [c.strip() for c in row_str.split("|")]
                if all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells):
                    i += 1
                    continue
                tbl_rows.append(cells)
                i += 1
            elems.append(_build_table(tbl_rows))
            elems.append(_para("", align="left", first_indent=0, space_before=0, space_after=80, line=240, sz_pt=10))
            continue

        # Tiêu đề Cấp 1 (# ...)
        if re.match(r"^#\s+", stripped):
            title = re.sub(r"^#\s+", "", stripped)
            title = re.sub(r"\s*\*\([^)]*\)\*\s*$", "", title).strip()
            if title.startswith("BÁO CÁO ĐỒ ÁN"):
                i += 1
                continue
            current_major = title.upper()
            elems.append(_para(current_major, align="center", first_indent=0, space_before=120, space_after=240, sz_pt=15, bold=True, page_break_before=True, style="Heading1"))
            i += 1
            continue

        # Tiêu đề Cấp 2 (## ...)
        if re.match(r"^##\s+", stripped):
            title = re.sub(r"^##\s+", "", stripped)
            title = re.sub(r"\s*\*\([^)]*\)\*\s*$", "", title).strip()
            is_front_major = title in (
                "LỜI CẢM ƠN", "LỜI CAM ĐOAN", "NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN",
                "DANH MỤC CÁC KÝ HIỆU, CÁC CHỮ VIẾT TẮT", "DANH MỤC CÁC BẢNG, HÌNH VẼ, ĐỒ THỊ",
                "MỤC LỤC", "LỜI MỞ ĐẦU", "CHƯƠNG 1. TỔNG QUAN",
            )
            if is_front_major:
                current_major = title.upper()
                elems.append(_para(current_major, align="center", first_indent=0, space_before=120, space_after=240, sz_pt=15, bold=True, page_break_before=(title not in ("LỜI CẢM ƠN", "LỜI MỞ ĐẦU")), style="Heading1"))
            else:
                elems.append(_para(title, align="left", first_indent=0, space_before=200, space_after=120, sz_pt=14, bold=True, style="Heading2"))
            i += 1
            continue

        # Tiêu đề Cấp 3 (### ...)
        if re.match(r"^###\s+", stripped):
            title = re.sub(r"^###\s+", "", stripped).strip()
            if re.match(r"^\d+\.\d+\.\s+", title):
                elems.append(_para(title.upper(), align="left", first_indent=0, space_before=200, space_after=120, sz_pt=14, bold=True, style="Heading2"))
            else:
                elems.append(_para(title, align="left", first_indent=0, space_before=160, space_after=100, sz_pt=13, bold=True, style="Heading3"))
            i += 1
            continue

        # Xử lý riêng các dòng MỤC LỤC và DANH MỤC CÁC BẢNG, HÌNH VẼ, ĐỒ THỊ bằng Right Tab + Dot Leader
        if current_major in ("MỤC LỤC", "DANH MỤC CÁC BẢNG, HÌNH VẼ, ĐỒ THỊ") and stripped.startswith("- "):
            leading_spaces = len(raw) - len(raw.lstrip(" "))
            item_text = stripped[2:].strip()
            m_dot = re.match(r"^(.*?)\s*\.{3,}\s*([0-9ivxIVX]+|x)?\s*$", item_text)
            if m_dot:
                lbl = m_dot.group(1).strip()
                pg = (m_dot.group(2) or "").strip()
            else:
                lbl = item_text
                pg = ""
            indent = 420 if leading_spaces >= 2 else 0
            is_bold_toc = lbl.startswith("**CHƯƠNG") or lbl.startswith("**KẾT LUẬN") or lbl.startswith("**TÀI LIỆU") or lbl.startswith("**PHỤ LỤC")
            elems.append(_toc_leader_para(lbl, page_str=pg, left_indent=indent, bold=is_bold_toc))
            i += 1
            continue

        # Hộp giữ chỗ [CHÈN HÌNH ...]
        if stripped.startswith("`[CHÈN ") or stripped.startswith("[CHÈN "):
            clean_box = stripped.strip("`")
            elems.append(_para(clean_box, align="center", first_indent=0, space_before=160, space_after=80, line=280, sz_pt=12, bold=True, italic=True, color="B91C1C", border_box=True))
            i += 1
            continue

        # Tiêu đề Hình / Bảng
        if stripped.startswith("**Hình ") or stripped.startswith("**Bảng "):
            is_fig = stripped.startswith("**Hình ")
            elems.append(_para(stripped, align="center" if is_fig else "left", first_indent=0, space_before=60 if is_fig else 160, space_after=160 if is_fig else 80, line=280, sz_pt=13))
            i += 1
            continue

        # Phương trình đánh số (2.1) .. (2.4)
        if re.search(r"\(\d+\.\d+\)\s*$", stripped):
            elems.append(_para(stripped, align="center", first_indent=0, space_before=100, space_after=100, line=280, sz_pt=13))
            i += 1
            continue

        # Dòng chấm nhận xét của GVHD
        if re.match(r"^\.{10,}$", stripped):
            elems.append(_para(stripped, align="left", first_indent=0, space_before=40, space_after=120, line=360, sz_pt=13))
            i += 1
            continue

        # Danh sách gạch đầu dòng / đánh số
        if stripped.startswith("- "):
            elems.append(_para("– " + stripped[2:].strip(), align="both", first_indent=0, left_indent=567, space_before=0, space_after=80, line=360, sz_pt=13))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", stripped):
            elems.append(_para(stripped, align="both", first_indent=0, left_indent=567, space_before=0, space_after=80, line=360, sz_pt=13))
            i += 1
            continue

        # Tài liệu tham khảo [1] ...
        if re.match(r"^\[\d+\]\s+", stripped):
            elems.append(_para(stripped, align="both", first_indent=0, left_indent=420, space_before=0, space_after=100, line=320, sz_pt=13))
            i += 1
            continue

        # Dòng chữ ký canh phải ở Lời cảm ơn / Lời cam đoan / Nhận xét GVHD
        if current_major in ("LỜI CẢM ƠN", "LỜI CAM ĐOAN", "NHẬN XÉT CỦA GIẢNG VIÊN HƯỚNG DẪN") and (
            stripped.startswith("*TP. Hồ Chí Minh")
            or stripped.startswith("*Nhóm sinh viên")
            or stripped.startswith("*Đại diện")
            or stripped.startswith("*(Ký")
            or stripped.startswith("**Giảng viên")
            or stripped.startswith("**ThS. Nguyễn Hữu Trung")
        ):
            elems.append(_para(stripped, align="right", first_indent=0, space_before=40, space_after=60, line=300, sz_pt=13))
            i += 1
            continue

        # Đoạn văn thông thường (thụt đầu dòng 1cm, giãn dòng 1.5, canh đều)
        elems.append(_para(stripped, align="both", first_indent=567, space_before=0, space_after=120, line=360, sz_pt=13))
        i += 1

    return elems


def _footer_num_xml() -> str:
    """Footer đánh số trang ở DƯỚI (canh giữa), Times New Roman 13."""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:ftr xmlns:w="{W_NS}">'
        '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
        f'<w:r>{_rpr(13)}<w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r>{_rpr(13)}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
        f'<w:r>{_rpr(13)}<w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r>{_rpr(13)}<w:t>1</w:t></w:r>'
        f'<w:r>{_rpr(13)}<w:fldChar w:fldCharType="end"/></w:r>'
        '</w:p></w:ftr>'
    )


def _empty_footer_xml() -> str:
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:ftr xmlns:w="{W_NS}"><w:p/></w:ftr>'


def _empty_header_xml() -> str:
    return f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:hdr xmlns:w="{W_NS}"><w:p/></w:hdr>'


def _styles_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:styles xmlns:w="{W_NS}">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
        '<w:sz w:val="26"/><w:szCs w:val="26"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="0"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="2"/></w:pPr></w:style>'
        '</w:styles>'
    )


def build_report_docx() -> Path:
    logo_bytes = _extract_logo_bytes()

    f1 = (BASE_DIR / "01_phan_mo_dau_va_chuong_1.md").read_text(encoding="utf-8")
    f2 = (BASE_DIR / "02_chuong_2_co_so_ly_thuyet.md").read_text(encoding="utf-8")
    f3 = (BASE_DIR / "03_chuong_3_thiet_ke_va_trien_khai.md").read_text(encoding="utf-8")
    f4 = (BASE_DIR / "04_chuong_4_ket_luan_tltk_phu_luc.md").read_text(encoding="utf-8")

    idx_loi_cam_on = f1.index("## LỜI CẢM ƠN")
    idx_loi_mo_dau = f1.index("## LỜI MỞ ĐẦU")
    front_matter_md = f1[idx_loi_cam_on:idx_loi_mo_dau]
    intro_ch1_md = f1[idx_loi_mo_dau:]

    idx_tltk = f4.index("# TÀI LIỆU THAM KHẢO")
    ch4_concl_md = f4[:idx_tltk]
    refs_app_md = f4[idx_tltk:]

    body_parts: List[str] = []

    # SECTION 1: Trang bìa chính + Trang bìa phụ (khung viền ĐEN y file mẫu + Logo HUTECH gốc + KHÔNG đánh số trang)
    body_parts.extend(_build_cover_page(page_break_before=False, logo_id=1))
    body_parts.extend(_build_cover_page(page_break_before=True, logo_id=2))
    body_parts.append(_sect_break_para(_make_sect_pr(footer_rid="rIdFtrEmpty", cover_border=True)))

    # SECTION 2: Lời cảm ơn -> Mục lục (số trang La Mã nhỏ i, ii, iii... ở DƯỚI - Footer giữa)
    body_parts.extend(_parse_markdown_blocks(front_matter_md))
    body_parts.append(_sect_break_para(_make_sect_pr(footer_rid="rIdFtrNum", num_fmt="lowerRoman", start_num=1)))

    # SECTION 3: Lời mở đầu -> Chương 1 -> Chương 2 -> Chương 3 -> Chương 4 -> Kết luận (số trang Ả Rập 1, 2, 3... ở DƯỚI - Footer giữa)
    body_parts.extend(_parse_markdown_blocks(intro_ch1_md))
    body_parts.extend(_parse_markdown_blocks(f2))
    body_parts.extend(_parse_markdown_blocks(f3))
    body_parts.extend(_parse_markdown_blocks(ch4_concl_md))
    body_parts.append(_sect_break_para(_make_sect_pr(footer_rid="rIdFtrNum", num_fmt="decimal", start_num=1)))

    # SECTION 4: Tài liệu tham khảo + Phụ lục (KHÔNG đánh số trang)
    body_parts.extend(_parse_markdown_blocks(refs_app_md))
    body_parts.append(_make_sect_pr(footer_rid="rIdFtrEmpty"))

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}">'
        f"<w:body>{''.join(body_parts)}</w:body>"
        "</w:document>"
    )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="jpeg" ContentType="image/jpeg"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>'
        '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '<Override PartName="/word/footer2.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
        '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        '<Relationship Id="rIdHdrEmpty" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>'
        '<Relationship Id="rIdFtrNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
        '<Relationship Id="rIdFtrEmpty" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer2.xml"/>'
        '<Relationship Id="rIdLogo" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/logo_hutech.jpeg"/>'
        '</Relationships>'
    )

    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/styles.xml", _styles_xml())
        zf.writestr("word/header1.xml", _empty_header_xml())
        zf.writestr("word/footer1.xml", _footer_num_xml())
        zf.writestr("word/footer2.xml", _empty_footer_xml())
        zf.writestr("word/media/logo_hutech.jpeg", logo_bytes)
        zf.writestr("word/document.xml", document_xml)

    return OUT_DOCX


if __name__ == "__main__":
    out = build_report_docx()
    print(f"Created HUTECH DOCX v2 successfully: {out} ({out.stat().st_size:,} bytes)")
