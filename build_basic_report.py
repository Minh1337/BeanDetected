"""Generate a clean, concise, beginner-friendly Vietnamese Word Report (Bao_Cao_CoBan.docx)
strictly synchronized with the executed pure-Scikit-learn notebook (Dry_Bean_CoBan_Colab.ipynb).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
RES_FILE = BASE_DIR / "results_basic.json"
FIG_DIR = BASE_DIR / "figures"
OUT_DOCX = BASE_DIR / "Bao_Cao_CoBan.docx"

MODEL_ORDER = ["KNN", "SVM", "Random Forest", "MLP"]

FEATURE_SIMPLE = [
    ("Area", "Diện tích vùng hạt đậu (pixel²)", "Phân biệt rõ giống hạt to (BOMBAY) và hạt nhỏ (DERMASON)."),
    ("Perimeter", "Chu vi đường viền hạt đậu (pixel)", "Phản ánh kích thước và độ dài biên hạt."),
    ("MajorAxisLength", "Độ dài trục lớn hình elip tương đương", "Tách giống hạt thon dài (HOROZ, CALI) khỏi hạt tròn."),
    ("MinorAxisLength", "Độ dài trục nhỏ hình elip tương đương", "Cho biết độ rộng thân hạt đậu."),
    ("AspectRation", "Tỷ lệ trục lớn / trục nhỏ", "Không phụ thuộc cỡ ảnh, đo mức độ thon dài của hạt."),
    ("Eccentricity", "Độ lệch tâm của elip (từ 0 đến 1)", "Càng gần 1 thì hạt càng dài; gần 0 thì hạt càng tròn."),
    ("ConvexArea", "Diện tích bao lồi nhỏ nhất chứa hạt", "Dùng để so sánh với Area nhằm biết hạt có bị lõm hay không."),
    ("EquivDiameter", "Đường kính hình tròn có cùng diện tích", "Thể hiện cỡ hạt theo chiều dài tuyến tính."),
    ("Extent", "Tỷ lệ diện tích hạt so với khung chữ nhật bao ngoài", "Phản ánh mức độ lấp đầy khung hình chữ nhật."),
    ("Solidity", "Độ đặc = Area / ConvexArea", "Phát hiện phần lõm đặc trưng ở rốn đậu."),
    ("roundness", "Độ tròn của hạt (từ 0 đến 1)", "Tách rất tốt giống hạt tròn đều (SEKER)."),
    ("Compactness", "Độ gọn = EquivDiameter / MajorAxisLength", "Đo mức độ cân đối hình dạng hạt."),
    ("ShapeFactor1–4", "4 hệ số hình dạng tổng hợp", "Kết hợp diện tích và hai trục elip giúp tách các giống kích thước gần nhau."),
]


def _set_cell_bg(cell: Any, hex_color: str) -> None:
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>'))


def _set_table_borders(table: Any) -> None:
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
            '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )


def _configure_doc() -> Document:
    doc = Document()
    doc.core_properties.title = "Phân loại các giống đậu bằng đặc trưng hình ảnh"
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.0)
        sec.different_first_page_header_footer = True
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run("Bài tập lớn Học máy và Học sâu – Phân loại giống đậu  |  Trang ")
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        hp._p.append(fld)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.2
    normal.paragraph_format.space_after = Pt(4.5)

    for level, size, color in [
        ("Heading 1", 14, RGBColor(0x1E, 0x3A, 0x8A)),
        ("Heading 2", 12.5, RGBColor(0x0F, 0x76, 0x6E)),
    ]:
        st = doc.styles[level]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(9)
        st.paragraph_format.space_after = Pt(3.5)
        st.paragraph_format.keep_with_next = True
    return doc


def _add_p(
    doc: Document,
    text: str,
    bold: bool = False,
    italic: bool = False,
    size: float = 12.0,
    align: Any = WD_ALIGN_PARAGRAPH.JUSTIFY,
    color: RGBColor | None = None,
    space_after: float = 4.5,
) -> Any:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color is not None:
        r.font.color.rgb = color
    return p


def _add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(12)
    r2 = p.add_run(body)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(12)


def _add_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    caption: str,
    font_size: float = 9.2,
    left_cols: tuple[int, ...] = (0,),
) -> None:
    cap = _add_p(doc, caption, bold=True, italic=True, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2.5)
    cap.paragraph_format.space_before = Pt(5)
    cap.paragraph_format.keep_with_next = True

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)
    tbl.rows[0]._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

    for i, h in enumerate(headers):
        cell = tbl.rows[0].cells[i]
        _set_cell_bg(cell, "1E3A8A")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row in enumerate(rows):
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        tbl.rows[r_idx + 1]._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for c_idx, val in enumerate(row):
            cell = tbl.rows[r_idx + 1].cells[c_idx]
            _set_cell_bg(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx in left_cols else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)

    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 6.1) -> None:
    path = FIG_DIR / filename
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(path), width=Inches(width_in))
    _add_p(doc, caption, italic=True, size=10.0, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)


def _add_code_block(doc: Document, title: str, code_text: str) -> None:
    p_t = _add_p(doc, title, bold=True, size=11.0, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
    p_t.paragraph_format.keep_with_next = True
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.rows[0]._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    cell = tbl.rows[0].cells[0]
    _set_cell_bg(cell, "F8FAFC")
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            '<w:left w:val="single" w:sz="12" w:space="0" w:color="1E3A8A"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            "</w:tcBorders>"
        )
    )
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.08
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(code_text.strip())
    r.font.name = "Consolas"
    r.font.size = Pt(8.8)
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    doc.add_paragraph().paragraph_format.space_after = Pt(2.5)


def _top_confusions(cm: List[List[int]], class_names: List[str], top_k: int = 4) -> str:
    mat = np.array(cm, dtype=int)
    pairs = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and mat[i, j] > 0:
                pairs.append((int(mat[i, j]), class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    return "; ".join(f"{s} → {d} ({c} mẫu)" for c, s, d in pairs[:top_k])


def build_report() -> Path:
    with open(RES_FILE, encoding="utf-8") as f:
        res = json.load(f)

    models = res["models"]
    tuning = res["tuning"]
    class_names: List[str] = res["class_names"]

    best_f1_name = max(MODEL_ORDER, key=lambda m: models[m]["macro_f1"])
    best_acc_name = max(MODEL_ORDER, key=lambda m: models[m]["accuracy"])
    fastest_pred = min(MODEL_ORDER, key=lambda m: models[m]["pred_time"])
    min_acc = min(models[m]["accuracy"] for m in MODEL_ORDER) * 100
    max_acc = max(models[m]["accuracy"] for m in MODEL_ORDER) * 100
    min_f1 = min(models[m]["macro_f1"] for m in MODEL_ORDER) * 100
    max_f1 = max(models[m]["macro_f1"] for m in MODEL_ORDER) * 100

    doc = _configure_doc()

    # =========================================================================
    # TRANG BÌA
    # =========================================================================
    _add_p(doc, "TRƯỜNG ĐẠI HỌC SƯ PHẠM HÀ NỘI", bold=True, size=13.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    _add_p(doc, "KHOA CÔNG NGHỆ THÔNG TIN", bold=True, size=13.0, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    _add_p(doc, "──────────", bold=True, size=12.0, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=36)

    _add_p(
        doc,
        "BÁO CÁO BÀI TẬP LỚN MÔN HỌC MÁY VÀ HỌC SÂU",
        bold=True, size=14.0, align=WD_ALIGN_PARAGRAPH.CENTER,
        color=RGBColor(0x1E, 0x3A, 0x8A), space_after=16,
    )
    _add_p(
        doc,
        "ĐỀ TÀI: PHÂN LOẠI CÁC GIỐNG ĐẬU\nBẰNG ĐẶC TRƯNG HÌNH ẢNH",
        bold=True, size=19.0, align=WD_ALIGN_PARAGRAPH.CENTER,
        color=RGBColor(0x0F, 0x17, 0x2A), space_after=14,
    )
    _add_p(
        doc,
        "Xây dựng và so sánh 4 mô hình KNN, SVM, Random Forest và MLP\n"
        "bằng thư viện Scikit-learn trên bộ dữ liệu Dry Bean Dataset (UCI)",
        italic=True, size=12.0, align=WD_ALIGN_PARAGRAPH.CENTER,
        color=RGBColor(0x33, 0x41, 0x55), space_after=36,
    )

    _add_table(
        doc,
        ["Vai trò", "Họ và tên sinh viên", "Mã sinh viên"],
        [
            ["Thành viên", "Nguyễn Công Minh", "735105069"],
            ["Thành viên", "Tống Văn Huy", "735105044"],
            ["Thành viên", "Nguyễn Bá Lương", "735105062"],
            ["Thành viên", "Nguyễn Duy Lương", "735105063"],
        ],
        caption="Danh sách thành viên nhóm thực hiện",
        font_size=10.5,
        left_cols=(1,),
    )

    _add_p(doc, "\n\n", space_after=18)
    _add_p(doc, "Hà Nội, Năm 2026", italic=True, size=12.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()

    # =========================================================================
    # TÓM TẮT
    # =========================================================================
    doc.add_heading("TÓM TẮT BÁO CÁO", level=1)
    _add_p(
        doc,
        f"Bài tập lớn này giải quyết bài toán phân loại 7 giống đậu khô (BARBUNYA, BOMBAY, CALI, DERMASON, HOROZ, SEKER, SIRA) dựa trên 16 đặc trưng hình học của bộ dữ liệu Dry Bean Dataset (UCI, gồm {res['n_raw']:,} mẫu gốc). "
        f"Để quy trình đơn giản, dễ hiểu nhưng vẫn đảm bảo độ chính xác cao, nhóm sử dụng hoàn toàn thư viện phổ biến Scikit-learn cho cả 4 mô hình: K-Nearest Neighbors (KNeighborsClassifier), Support Vector Machine (SVC), Random Forest (RandomForestClassifier) và Mạng nơ-ron đa tầng MLP (MLPClassifier)."
    )
    _add_p(
        doc,
        f"Sau khi loại bỏ {res['n_dups']} dòng trùng lặp còn {res['n_clean']:,} mẫu, dữ liệu được chia theo tỷ lệ 80% huấn luyện ({res['n_train']:,} mẫu) và 20% kiểm tra ({res['n_test']:,} mẫu) giữ nguyên tỷ lệ các lớp, đồng thời chuẩn hóa bằng StandardScaler (chỉ fit trên tập Train). "
        f"Nhóm thử nghiệm các tham số chính bằng 5-Fold Cross Validation rồi đánh giá trên tập Test. "
        f"Cả 4 mô hình đều đạt kết quả tốt (Accuracy từ {min_acc:.2f}% đến {max_acc:.2f}%, Macro-F1 từ {min_f1:.2f}% đến {max_f1:.2f}%). "
        f"Trong đó, {best_f1_name} đạt kết quả cao nhất (Accuracy = {models[best_f1_name]['accuracy']*100:.2f}%, Macro-F1 = {models[best_f1_name]['macro_f1']*100:.2f}%), còn {fastest_pred} có tốc độ dự đoán nhanh nhất ({models[fastest_pred]['pred_time']:.4f} giây cho {res['n_test']:,} mẫu). "
        f"Toàn bộ mã nguồn được đóng gói gọn nhẹ trong 1 file Google Colab (Dry_Bean_CoBan_Colab.ipynb), bấm Run all là chạy hoàn chỉnh."
    )

    # =========================================================================
    # 1. GIỚI THIỆU
    # =========================================================================
    doc.add_heading("1. GIỚI THIỆU ĐỀ TÀI", level=1)

    doc.add_heading("1.1. Đặt vấn đề", level=2)
    _add_p(
        doc,
        "Trong nông nghiệp và chế biến thực phẩm, việc phân loại đúng giống đậu giúp đảm bảo độ đồng đều về chất lượng, thời gian nấu và giá trị thương mại. "
        "Nếu phân loại thủ công bằng mắt thường sẽ tốn nhiều thời gian, dễ sai sót khi gặp các giống đậu có kích thước gần giống nhau. "
        "Ứng dụng Học máy (Machine Learning) và Học sâu (Deep Learning) trên các đặc trưng hình dạng đo được từ ảnh hạt đậu là hướng tiếp cận hiệu quả và tự động."
    )

    doc.add_heading("1.2. Mục tiêu và phạm vi thực hiện", level=2)
    _add_bullet(doc, "Khám phá và làm sạch dữ liệu: ", "Tìm hiểu 16 đặc trưng hình học của bộ dữ liệu Dry Bean Dataset (UCI), phát hiện dữ liệu trùng lặp và mất cân bằng lớp, trực quan hóa bằng biểu đồ và PCA 2D.")
    _add_bullet(doc, "Xây dựng và so sánh 4 mô hình cơ bản: ", "Áp dụng 4 mô hình có sẵn của Scikit-learn gồm KNN, SVM, Random Forest và MLP (mạng nơ-ron đa tầng); thử nghiệm thay đổi các tham số chính bằng 5-Fold Cross Validation.")
    _add_bullet(doc, "Đánh giá và phân tích kết quả: ", "So sánh độ chính xác (Accuracy, Precision, Recall, Macro-F1), thời gian chạy, phân tích ma trận nhầm lẫn để chỉ ra nguyên nhân sai số và đề xuất mô hình phù hợp nhất.")

    # =========================================================================
    # 2. DỮ LIỆU VÀ TIỀN XỬ LÝ
    # =========================================================================
    doc.add_heading("2. DỮ LIỆU VÀ TIỀN XỬ LÝ", level=1)

    doc.add_heading("2.1. Giới thiệu bộ dữ liệu và Khám phá dữ liệu (EDA)", level=2)
    ratio = max(res["class_counts"].values()) / min(res["class_counts"].values())
    _add_p(
        doc,
        f"Bộ dữ liệu Dry Bean Dataset (UCI, Koklu & Ozkan, 2020) là dữ liệu dạng bảng gồm {res['n_raw']:,} mẫu và 17 cột (16 cột đặc trưng hình dạng đã trích sẵn từ ảnh hạt đậu và 1 cột nhãn Class gồm 7 giống đậu). "
        f"Qua kiểm tra ban đầu, dữ liệu không có giá trị bị thiếu (Missing = {res['n_missing']}), tuy nhiên có {res['n_dups']} dòng bị trùng lặp hoàn toàn. "
        f"Số lượng mẫu giữa các giống đậu không đồng đều: giống nhiều nhất là DERMASON ({res['class_counts']['DERMASON']:,} mẫu), trong khi giống ít nhất là BOMBAY ({res['class_counts']['BOMBAY']:,} mẫu), chênh lệch khoảng {ratio:.2f} lần."
    )

    _add_table(
        doc,
        ["Đặc trưng", "Ý nghĩa cơ bản", "Vai trò khi phân loại"],
        [[a, b, c] for a, b, c in FEATURE_SIMPLE],
        caption="Bảng 2.1. Tóm tắt ý nghĩa 16 đặc trưng hình học của bộ dữ liệu Dry Bean",
        font_size=8.6,
        left_cols=(0, 1, 2),
    )

    _add_figure(
        doc,
        "fig1_eda.png",
        f"Hình 2.1. Khám phá dữ liệu: Phân bố 7 giống đậu, Ma trận tương quan 16 đặc trưng và Giảm chiều PCA 2D ({res['pca_var_2d']:.1f}% phương sai).",
        width_in=6.3,
    )
    _add_p(
        doc,
        "Quan sát Hình 2.1 cho thấy: (1) Các đặc trưng về kích thước như Area, Perimeter, ConvexArea, EquivDiameter có tương quan dương rất mạnh với nhau (màu đỏ đậm trên heatmap); "
        "(2) Khi chiếu xuống không gian 2 chiều bằng PCA, giống BOMBAY tách biệt hoàn toàn nhờ kích thước vượt trội, giống SEKER và HOROZ tách khá rõ, còn hai cặp SIRA–DERMASON và BARBUNYA–CALI chồng lấn nhau khá nhiều."
    )

    doc.add_heading("2.2. Các bước tiền xử lý dữ liệu", level=2)
    _add_bullet(doc, "Bước 1 – Xóa dòng trùng lặp: ", f"Loại bỏ {res['n_dups']} dòng trùng lặp bằng drop_duplicates() còn {res['n_clean']:,} mẫu duy nhất, tránh trường hợp cùng một hạt đậu vừa nằm trong tập huấn luyện vừa nằm trong tập kiểm tra.")
    _add_bullet(doc, "Bước 2 – Mã hóa nhãn: ", "Chuyển tên 7 giống đậu dạng chữ sang số từ 0 đến 6 bằng LabelEncoder.")
    _add_bullet(doc, "Bước 3 – Chia tập Train / Test (80/20): ", f"Dùng train_test_split(..., test_size=0.2, random_state=42, stratify=y) để chia thành {res['n_train']:,} mẫu Train và {res['n_test']:,} mẫu Test, giữ đúng tỷ lệ của cả 7 giống đậu ở hai tập.")
    _add_bullet(doc, "Bước 4 – Chuẩn hóa dữ liệu: ", "Các đặc trưng có đơn vị chênh lệch rất lớn (ví dụ Area lên tới hàng trăm nghìn, còn ShapeFactor chỉ cỡ 0,001). Nhóm dùng StandardScaler đưa dữ liệu về trung bình 0, độ lệch chuẩn 1 cho KNN, SVM và MLP. Lưu ý chỉ gọi fit_transform() trên tập Train và chỉ gọi transform() trên tập Test để không bị rò rỉ dữ liệu. Riêng Random Forest dựa trên cây quyết định nên dùng trực tiếp dữ liệu gốc.")

    # =========================================================================
    # 3. PHƯƠNG PHÁP VÀ THUẬT TOÁN
    # =========================================================================
    doc.add_heading("3. CÁC THUẬT TOÁN VÀ PHƯƠNG PHÁP ĐÁNH GIÁ", level=1)

    doc.add_heading("3.1. Bốn mô hình phân loại sử dụng từ Scikit-learn", level=2)
    _add_bullet(
        doc,
        "1. K-Nearest Neighbors – KNN (KNeighborsClassifier): ",
        "Khi cần phân loại một hạt đậu mới, thuật toán tính khoảng cách từ hạt đó đến các hạt trong tập huấn luyện, chọn ra K hạt gần nhất rồi bỏ phiếu chọn giống đậu chiếm đa số (kết hợp trọng số khoảng cách weights='distance' để các điểm ở gần có tiếng nói cao hơn).",
    )
    _add_bullet(
        doc,
        "2. Support Vector Machine – SVM (SVC): ",
        "Tìm ranh giới (siêu phẳng) phân tách các lớp sao cho khoảng cách lề đến các điểm dữ liệu gần nhất là lớn nhất. Khi dữ liệu không tách thẳng được, SVM dùng hàm nhân (kernel) như RBF để ánh xạ sang không gian mới và tách ranh giới cong rất hiệu quả. Hệ số C điều chỉnh mức độ phạt các điểm phân loại sai.",
    )
    _add_bullet(
        doc,
        "3. Random Forest (RandomForestClassifier): ",
        "Xây dựng nhiều cây quyết định độc lập trên các tập dữ liệu con lấy mẫu ngẫu nhiên rồi lấy kết quả bỏ phiếu chung của cả rừng cây. Nhờ kết hợp nhiều cây nên mô hình giảm hẳn hiện tượng học vẹt (overfitting), không cần chuẩn hóa dữ liệu và cho biết luôn đặc trưng nào quan trọng nhất (.feature_importances_).",
    )
    _add_bullet(
        doc,
        "4. Mạng nơ-ron đa tầng – MLP (MLPClassifier): ",
        "Mô hình Học sâu gồm nhiều tầng nơ-ron kết nối đầy đủ (ví dụ 16 đầu vào → các tầng ẩn → 7 đầu ra), sử dụng hàm kích hoạt phi tuyến ReLU và thuật toán tối ưu Adam để tự học trọng số qua nhiều vòng lặp (epoch). Trong Scikit-learn, lớp MLPClassifier cho phép khai báo ngắn gọn, hỗ trợ tự dừng sớm (early_stopping=True) và lưu sẵn đường cong hàm mất mát (loss_curve_).",
    )

    doc.add_heading("3.2. Cách chọn tham số và độ đo đánh giá", level=2)
    _add_p(
        doc,
        "Để chọn tham số khách quan mà không làm lộ tập Test, nhóm dùng kỹ thuật 5-Fold Cross Validation (hàm cross_val_score với cv=5) ngay trên tập Train: chia tập Train thành 5 phần, lần lượt dùng 4 phần để học và 1 phần để kiểm tra rồi lấy điểm trung bình. "
        "Sau khi tìm được tham số tốt nhất, mỗi mô hình được huấn luyện lại trên toàn bộ tập Train và chấm điểm một lần duy nhất trên tập Test độc lập."
    )
    _add_p(
        doc,
        "Vì đây là bài toán phân loại 7 giống đậu (không phải hồi quy nên không dùng MSE/MAE) và số lượng mẫu giữa các lớp bị lệch, nhóm sử dụng 4 độ đo chuẩn: "
        "Accuracy (tỷ lệ đoán đúng chung), Precision (độ chính xác khi dự đoán một giống đậu), Recall (tỷ lệ tìm đúng hết các hạt của giống đậu đó) và đặc biệt ưu tiên Macro-F1 (trung bình cộng F1 của cả 7 giống đậu, đánh giá công bằng cho cả giống ít mẫu như BOMBAY lẫn giống nhiều mẫu như DERMASON)."
    )

    # =========================================================================
    # 4. KẾT QUẢ THỰC NGHIỆM VÀ SO SÁNH
    # =========================================================================
    doc.add_heading("4. KẾT QUẢ THỰC NGHIỆM VÀ SO SÁNH", level=1)

    doc.add_heading("4.1. Kết quả thử nghiệm tham số bằng 5-Fold Cross Validation", level=2)
    t_knn, t_svm, t_rf, t_mlp = tuning["knn"], tuning["svm"], tuning["rf"], tuning["mlp"]
    _add_bullet(
        doc,
        "KNN: ",
        f"Khi K = 1, mô hình dễ bị nhiễu nên điểm CV chỉ đạt {t_knn['scores'][0]*100:.2f}%; khi tăng K lên vùng 11–21, điểm tăng và đạt cao nhất ở K = {t_knn['best_k']} (CV Macro-F1 = {t_knn['best_cv']*100:.2f}%). "
        f"Đặc biệt, nếu bỏ bước chuẩn hóa StandardScaler (với K = 7), Macro-F1 tụt mạnh từ {t_knn['scaled_k7']*100:.2f}% xuống chỉ còn {t_knn['unscaled_k7']*100:.2f}% (giảm {(t_knn['scaled_k7']-t_knn['unscaled_k7'])*100:.2f} điểm phần trăm).",
    )
    _add_bullet(
        doc,
        "SVM: ",
        f"Hạt nhân phi tuyến RBF cho kết quả cao hơn hẳn Linear và Polynomial. Cấu hình tốt nhất là kernel = '{t_svm['best_kernel']}', C = {t_svm['best_c']:g} đạt CV Macro-F1 = {t_svm['best_cv']*100:.2f}%.",
    )
    _add_bullet(
        doc,
        "Random Forest: ",
        f"Tăng số cây lên 100 và cho phép cây đủ sâu (max_depth = {t_rf['best_depth']}) giúp mô hình học tốt hơn hẳn khi giới hạn max_depth = 10, đạt CV Macro-F1 = {t_rf['best_cv']*100:.2f}%.",
    )
    _add_bullet(
        doc,
        "MLP (MLPClassifier): ",
        f"Cả 3 cấu trúc mạng (32,), (64, 32) và (128, 64, 32) đều đạt trên 93,7% CV Macro-F1; cấu trúc tốt nhất là {tuple(t_mlp['best_arch'])} (CV Macro-F1 = {t_mlp['best_cv']*100:.2f}%, tự dừng sớm ở epoch {t_mlp['n_iter']}).",
    )

    _add_table(
        doc,
        ["Mô hình", "Các tham số đã thử", "Tham số tốt nhất", "5-Fold CV Macro-F1"],
        [
            ["KNN", "K ∈ {1, 3, 5, 7, 11, 15, 21} + bỏ chuẩn hóa", f"n_neighbors={t_knn['best_k']}, weights='distance'", f"{t_knn['best_cv']*100:.2f}%"],
            ["SVM", "kernel ∈ {linear, poly, rbf}, C ∈ {0.1, 1, 10}", f"kernel='{t_svm['best_kernel']}', C={t_svm['best_c']:g}", f"{t_svm['best_cv']*100:.2f}%"],
            ["Random Forest", "n_estimators ∈ {20, 50, 100}, max_depth ∈ {10, 20, None}", f"n_estimators={t_rf['best_n']}, max_depth={t_rf['best_depth']}", f"{t_rf['best_cv']*100:.2f}%"],
            ["MLP", "hidden_layer_sizes ∈ {(32,), (64,32), (128,64,32)}", f"hidden_layer_sizes={tuple(t_mlp['best_arch'])}, adam, relu", f"{t_mlp['best_cv']*100:.2f}%"],
        ],
        caption="Bảng 4.1. Tổng hợp kết quả thử nghiệm và chọn tham số tốt nhất (5-Fold CV)",
        font_size=8.6,
        left_cols=(0, 1, 2),
    )

    _add_figure(
        doc,
        "fig2_tuning.png",
        "Hình 4.1. Ảnh hưởng của các tham số chính lên 5-Fold CV Macro-F1 ở 4 mô hình.",
        width_in=6.2,
    )

    doc.add_heading("4.2. So sánh hiệu suất 4 mô hình trên tập Test độc lập", level=2)
    sum_rows = []
    for m in MODEL_ORDER:
        mm = models[m]
        sum_rows.append([
            m,
            f"{mm['accuracy']*100:.2f}%",
            f"{mm['precision']*100:.2f}%",
            f"{mm['recall']*100:.2f}%",
            f"{mm['macro_f1']*100:.2f}%",
            f"{mm['train_time']:.3f} s",
            f"{mm['pred_time']:.4f} s",
        ])
    _add_table(
        doc,
        ["Mô hình", "Accuracy", "Precision", "Recall", "Macro-F1", "Thời gian Train", "Thời gian Dự đoán"],
        sum_rows,
        caption=f"Bảng 4.2. So sánh hiệu suất và thời gian chạy 4 mô hình trên tập Test (N = {res['n_test']:,})",
        font_size=8.8,
        left_cols=(0,),
    )

    top5_str = ", ".join(f"{it['feature']} ({it['importance']*100:.1f}%)" for it in res["rf_top5_features"])
    _add_p(
        doc,
        f"Nhận xét từ Bảng 4.2 và Hình 4.2: Cả 4 mô hình đều phân loại rất tốt trên tập Test với Accuracy từ {min_acc:.2f}% đến {max_acc:.2f}% và Macro-F1 từ {min_f1:.2f}% đến {max_f1:.2f}%. "
        f"Mô hình {best_f1_name} dẫn đầu về cả Macro-F1 ({models[best_f1_name]['macro_f1']*100:.2f}%) và Accuracy ({models[best_acc_name]['accuracy']*100:.2f}%). "
        f"Về tốc độ, KNN hầu như không tốn thời gian huấn luyện ({models['KNN']['train_time']:.3f}s), còn {fastest_pred} có tốc độ dự đoán nhanh nhất ({models[fastest_pred]['pred_time']:.4f}s cho {res['n_test']:,} mẫu). "
        f"Từ Random Forest, 5 đặc trưng đóng góp lớn nhất vào việc phân loại là: {top5_str}. Đường cong Loss của MLP giảm mượt và hội tụ ổn định trước khi tự dừng sớm."
    )

    _add_figure(
        doc,
        "fig3_comparison.png",
        "Hình 4.2. So sánh Accuracy/Macro-F1, thời gian huấn luyện, mức độ quan trọng đặc trưng (Random Forest) và đường cong Loss của MLP.",
        width_in=6.2,
    )
    _add_figure(
        doc,
        "fig4_confusion.png",
        "Hình 4.3. Ma trận nhầm lẫn (số lượng mẫu dự đoán đúng/nhầm) của 4 mô hình trên tập Test.",
        width_in=6.0,
    )

    # =========================================================================
    # 5. PHÂN TÍCH SAI SỐ VÀ LỰA CHỌN MÔ HÌNH
    # =========================================================================
    doc.add_heading("5. PHÂN TÍCH SAI SỐ VÀ LỰA CHỌN MÔ HÌNH", level=1)

    doc.add_heading("5.1. Phân tích kết quả theo từng giống đậu", level=2)
    pc_rows = []
    for cname in class_names:
        sup = res["test_support"][cname]
        pc_rows.append([cname, str(sup)] + [f"{models[m]['per_class_f1'][cname]*100:.2f}%" for m in MODEL_ORDER])
    _add_table(
        doc,
        ["Giống đậu", "Số mẫu Test", "KNN", "SVM", "Random Forest", "MLP"],
        pc_rows,
        caption="Bảng 5.1. F1-Score chi tiết theo 7 giống đậu trên tập Test",
        font_size=9.0,
        left_cols=(0,),
    )
    _add_figure(
        doc,
        "fig5_per_class_f1.png",
        "Hình 5.1. So sánh F1-Score của 4 mô hình trên từng giống đậu.",
        width_in=5.5,
    )

    top_errs = _top_confusions(models[best_f1_name]["confusion_matrix"], class_names, top_k=4)
    _add_p(
        doc,
        f"Kết quả theo từng giống đậu cho thấy: giống BOMBAY đạt F1 tuyệt đối 100,00% trên cả 4 mô hình nhờ hạt to vượt trội; hai giống HOROZ và SEKER cũng đạt rất cao (trên 93,5%–95%). "
        f"Ngược lại, giống SIRA có điểm thấp nhất (~86%–87%). Trên mô hình tốt nhất ({best_f1_name}), các cặp hay bị nhầm lẫn nhất là: {top_errs}. "
        f"Lý do rất dễ hiểu: hạt SIRA với DERMASON và hạt BARBUNYA với CALI có kích thước và hình dáng khá giống nhau, trong khi bộ dữ liệu chỉ lưu 16 đặc trưng hình học mà không có thông tin màu sắc hay vân vỏ hạt."
    )

    doc.add_heading("5.2. So sánh ưu – nhược điểm và lựa chọn mô hình", level=2)
    _add_table(
        doc,
        ["Mô hình", "Ưu điểm chính", "Nhược điểm chính", "Khuyến nghị áp dụng"],
        [
            [
                "KNN",
                "Đơn giản, dễ hiểu, gần như không tốn thời gian huấn luyện.",
                "Phải chuẩn hóa dữ liệu (bỏ chuẩn hóa tụt >20% F1); tốn RAM lưu tập Train.",
                "Thử nghiệm nhanh làm mô hình cơ sở (baseline).",
            ],
            [
                "SVM (RBF)",
                "Tách biên phi tuyến rất tốt, đạt Accuracy và Macro-F1 cao nhất trên tập Test.",
                "Huấn luyện chậm hơn nếu dữ liệu lên rất lớn; khó giải thích trực quan.",
                "Chọn khi ưu tiên độ chính xác cao nhất trên tập dữ liệu cỡ vừa.",
            ],
            [
                "Random Forest",
                "Không cần chuẩn hóa, ít bị học vẹt (overfitting), xem được đặc trưng quan trọng nhất.",
                "Kích thước mô hình lớn hơn vì chứa nhiều cây quyết định.",
                "Chọn khi cần giải thích đặc trưng nào quan trọng trong nông nghiệp.",
            ],
            [
                "MLP",
                "Mạng nơ-ron học tốt quan hệ phi tuyến, dự đoán nhanh nhất, code rất ngắn với MLPClassifier.",
                "Cần thử chọn số tầng ẩn và learning rate hợp lý.",
                "Chọn cho hệ thống thực tế cần dự đoán nhanh, dữ liệu lớn.",
            ],
        ],
        caption="Bảng 5.2. Tổng kết ưu điểm, nhược điểm và khuyến nghị chọn mô hình",
        font_size=8.8,
        left_cols=(0, 1, 2, 3),
    )

    # =========================================================================
    # 6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN
    # =========================================================================
    doc.add_heading("6. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN", level=1)
    _add_bullet(
        doc,
        "Kết quả đạt được: ",
        f"Nhóm đã hoàn thành đầy đủ quy trình Học máy và Học sâu từ khám phá dữ liệu, tiền xử lý chống trùng lặp và rò rỉ dữ liệu, đến thử nghiệm tham số và đánh giá 4 mô hình có sẵn của Scikit-learn (KNN, SVM, Random Forest, MLP). "
        f"Mô hình tốt nhất là {best_f1_name} đạt Accuracy = {models[best_f1_name]['accuracy']*100:.2f}% và Macro-F1 = {models[best_f1_name]['macro_f1']*100:.2f}% trên tập kiểm tra độc lập.",
    )
    _add_bullet(
        doc,
        "Điểm hạn chế: ",
        "Bộ dữ liệu chỉ chứa thông tin hình học nên vẫn còn nhầm lẫn giữa các giống đậu có hình dạng gần giống nhau (SIRA–DERMASON, BARBUNYA–CALI).",
    )
    _add_bullet(
        doc,
        "Hướng phát triển: ",
        "Trong tương lai có thể bổ sung thêm đặc trưng về màu sắc/vân vỏ hạt từ ảnh chụp thực tế hoặc dùng mạng CNN phân loại trực tiếp từ ảnh gốc để giảm nhầm lẫn giữa các giống đồng hình.",
    )

    # =========================================================================
    # PHỤ LỤC
    # =========================================================================
    doc.add_heading("PHỤ LỤC", level=1)

    doc.add_heading("Phụ lục A. Mã nguồn cốt lõi (100% Scikit-learn cơ bản)", level=2)
    _add_p(
        doc,
        "Toàn bộ mã nguồn đã được đóng gói trong file Google Colab Dry_Bean_CoBan_Colab.ipynb (tự tải dữ liệu UCI, chạy hoàn chỉnh dưới 1 phút với Runtime → Run all). Dưới đây là đoạn mã cốt lõi của bước tiền xử lý và huấn luyện cả 4 mô hình:"
    )

    _add_code_block(
        doc,
        "1. Tiền xử lý cơ bản (xóa trùng, chia 80/20 giữ tỷ lệ lớp, chuẩn hóa StandardScaler):",
        """df_clean = df.drop_duplicates().reset_index(drop=True)
X = df_clean[feature_cols].values
y = LabelEncoder().fit_transform(df_clean["Class"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)""",
    )

    _add_code_block(
        doc,
        "2. Khai báo và huấn luyện 4 mô hình bằng thư viện Scikit-learn:",
        f"""from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

# 1. KNN
knn_model = KNeighborsClassifier(n_neighbors={t_knn['best_k']}, weights="distance")
knn_model.fit(X_train_scaled, y_train)

# 2. SVM
svm_model = SVC(kernel="{t_svm['best_kernel']}", C={t_svm['best_c']:g}, random_state=42)
svm_model.fit(X_train_scaled, y_train)

# 3. Random Forest (không cần chuẩn hóa)
rf_model = RandomForestClassifier(n_estimators={t_rf['best_n']}, max_depth={t_rf['best_depth']}, random_state=42)
rf_model.fit(X_train, y_train)

# 4. MLP - Mạng nơ-ron đa tầng
mlp_model = MLPClassifier(
    hidden_layer_sizes={tuple(t_mlp['best_arch'])},
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    batch_size=32,
    max_iter=100,
    early_stopping=True,
    random_state=42
)
mlp_model.fit(X_train_scaled, y_train)""",
    )

    doc.add_heading("Phụ lục B. Tài liệu tham khảo", level=2)
    refs = [
        "[1] Koklu, M., & Ozkan, I. A. (2020). Multiclass classification of dry beans using computer vision and machine learning techniques. Computers and Electronics in Agriculture, 174, 105507.",
        "[2] Dry Bean Dataset – UCI Machine Learning Repository (ID: 602). https://archive.ics.uci.edu/dataset/602/dry+bean+dataset",
        "[3] Tài liệu chính thức thư viện Scikit-learn (KNeighborsClassifier, SVC, RandomForestClassifier, MLPClassifier). https://scikit-learn.org/",
    ]
    for ref in refs:
        _add_p(doc, ref, size=10.5, space_after=3)

    doc.save(OUT_DOCX)
    print(f"Generated {OUT_DOCX}")
    return OUT_DOCX


if __name__ == "__main__":
    build_report()
