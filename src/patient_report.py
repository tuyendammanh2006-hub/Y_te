"""
patient_report.py
==================
Sinh Patient Report dạng PDF cho MỘT bệnh nhân cụ thể: dự đoán nguy cơ, các
yếu tố SHAP ảnh hưởng nhiều nhất, và khuyến nghị — để bệnh nhân/bác sĩ có thể
tải về, lưu trữ, hoặc in ra thay vì chỉ xem trên màn hình Dashboard.

Dùng font DejaVu Sans (có sẵn trên hệ thống, hỗ trợ đầy đủ dấu tiếng Việt) —
font mặc định của reportlab (Helvetica) KHÔNG hỗ trợ dấu tiếng Việt.
"""
import io
import os
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

_FONT_REGISTERED = False


def _find_dejavu_font(filename: str) -> str:
    """Return an absolute path to *filename* (e.g. 'DejaVuSans.ttf').

    Search order:
      1. assets/fonts/ folder bundled with the project (works on any OS)
      2. Windows system fonts  (C:\\Windows\\Fonts)
      3. Linux/macOS system path (/usr/share/fonts/truetype/dejavu)
    """
    from pathlib import Path

    # 1. Project-bundled fonts — use Path.resolve() so __file__ is always absolute
    #    even when Streamlit changes cwd at runtime.
    here = Path(__file__).resolve().parent
    for candidate in [
        here / ".." / "assets" / "fonts" / filename,
        here / "assets" / "fonts" / filename,
        here / "fonts" / filename,
    ]:
        candidate = candidate.resolve()
        if candidate.is_file():
            return str(candidate)

    # 2. Windows system fonts
    win_root = os.environ.get("SystemRoot", r"C:\Windows")
    win_fonts = Path(win_root) / "Fonts" / filename
    if win_fonts.is_file():
        return str(win_fonts)

    # 3. Linux/macOS system path
    linux_path = Path("/usr/share/fonts/truetype/dejavu") / filename
    if linux_path.is_file():
        return str(linux_path)

    raise FileNotFoundError(
        f"Cannot locate font '{filename}'. "
        f"Expected it at: {here / '..' / 'assets' / 'fonts' / filename}\n"
        "Please place DejaVuSans.ttf and DejaVuSans-Bold.ttf in the project's assets/fonts/ directory."
    )


def _ensure_font():
    global _FONT_REGISTERED
    if _FONT_REGISTERED:
        return
    pdfmetrics.registerFont(TTFont("VN", _find_dejavu_font("DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("VN-Bold", _find_dejavu_font("DejaVuSans-Bold.ttf")))
    _FONT_REGISTERED = True


def _styles():
    _ensure_font()
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle("VNTitle", fontName="VN-Bold", fontSize=18, leading=22, spaceAfter=6, textColor=colors.HexColor("#0F2A3D")))
    ss.add(ParagraphStyle("VNH2", fontName="VN-Bold", fontSize=13, leading=16, spaceBefore=14, spaceAfter=6, textColor=colors.HexColor("#0d9488")))
    ss.add(ParagraphStyle("VNBody", fontName="VN", fontSize=10, leading=14))
    ss.add(ParagraphStyle("VNSmall", fontName="VN", fontSize=8, leading=11, textColor=colors.HexColor("#5B7590")))
    ss.add(ParagraphStyle("VNDisclaimer", fontName="VN", fontSize=9, leading=12, textColor=colors.HexColor("#7A1F1F"), backColor=colors.HexColor("#FEF2F2")))
    return ss


def _risk_color(level):
    return {"Thấp": colors.HexColor("#2F9E5B"), "Trung bình": colors.HexColor("#D9A400"), "Cao": colors.HexColor("#D1483D")}.get(level, colors.grey)


def generate_patient_report_pdf(disease_label, model_name, prob, risk_level_str,
                                 input_data, feature_labels, shap_top,
                                 recommendations, similar_patients_summary=None):
    """Sinh PDF Patient Report, trả về bytes (để dùng trực tiếp với
    st.download_button, không cần ghi file tạm ra đĩa).

    Tham số:
      disease_label: tên bệnh tiếng Việt (vd. "Bệnh tim mạch")
      model_name: tên thuật toán đang dùng (vd. "CatBoost")
      prob: xác suất nguy cơ dự đoán (0-1)
      risk_level_str: "Thấp"/"Trung bình"/"Cao"
      input_data: dict các giá trị đầu vào bệnh nhân đã nhập
      feature_labels: dict map tên cột kỹ thuật -> tên hiển thị tiếng Việt (có thể rỗng)
      shap_top: list of (feature_name, shap_value, feature_value) đã sort theo |shap_value| giảm dần
      recommendations: list các dòng khuyến nghị (string, có thể chứa markdown nhẹ ":color[...]")
      similar_patients_summary: string tóm tắt Top bệnh nhân tương tự (tuỳ chọn)
    """
    ss = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                             leftMargin=2 * cm, rightMargin=2 * cm)
    story = []

    story.append(Paragraph("BÁO CÁO ĐÁNH GIÁ NGUY CƠ SỨC KHỎE", ss["VNTitle"]))
    story.append(Paragraph(f"Bài toán: {disease_label} | Mô hình: {model_name}", ss["VNBody"]))
    story.append(Paragraph(f"Ngày tạo: {datetime.now().strftime('%d/%m/%Y %H:%M')}", ss["VNSmall"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "⚠️ Báo cáo này do một hệ thống Học máy sinh ra dựa trên thống kê, CHỈ MANG TÍNH THAM "
        "KHẢO. Đây KHÔNG phải chẩn đoán y khoa và KHÔNG thay thế việc thăm khám, xét nghiệm, hoặc "
        "tư vấn trực tiếp từ bác sĩ có chuyên môn. Mọi quyết định về sức khỏe cần được đưa ra bởi "
        "chuyên gia y tế.", ss["VNDisclaimer"]
    ))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#E2E8F0")))

    # --- Kết quả dự đoán ---
    story.append(Paragraph("Kết quả dự đoán", ss["VNH2"]))
    risk_table = Table(
        [["Xác suất nguy cơ", f"{prob*100:.1f}%"], ["Mức độ", risk_level_str]],
        colWidths=[6 * cm, 6 * cm],
    )
    risk_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "VN"),
        ("FONTNAME", (1, 1), (1, 1), "VN-Bold"),
        ("TEXTCOLOR", (1, 1), (1, 1), _risk_color(risk_level_str)),
        ("FONTSIZE", (0, 0), (-1, -1), 11),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
    ]))
    story.append(risk_table)
    story.append(Spacer(1, 10))

    # --- Thông tin bệnh nhân đã nhập ---
    story.append(Paragraph("Thông tin đã nhập", ss["VNH2"]))
    rows = [["Chỉ số", "Giá trị"]]
    for k, v in input_data.items():
        label = feature_labels.get(k, k) if feature_labels else k
        rows.append([str(label), str(v)])
    patient_table = Table(rows, colWidths=[8 * cm, 6 * cm])
    patient_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "VN"),
        ("FONTNAME", (0, 0), (-1, 0), "VN-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d9488")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(patient_table)
    story.append(Spacer(1, 10))

    # --- SHAP: yếu tố ảnh hưởng nhiều nhất ---
    if shap_top:
        story.append(Paragraph("Các yếu tố ảnh hưởng nhiều nhất đến kết quả (SHAP)", ss["VNH2"]))
        shap_rows = [["Yếu tố", "Giá trị đo", "Ảnh hưởng"]]
        for feat, sv, fv in shap_top:
            label = feature_labels.get(feat, feat) if feature_labels else feat
            direction = "↑ Tăng nguy cơ" if sv > 0 else "↓ Giảm nguy cơ"
            shap_rows.append([str(label), str(fv), direction])
        shap_table = Table(shap_rows, colWidths=[6 * cm, 4 * cm, 4 * cm])
        shap_table.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "VN"),
            ("FONTNAME", (0, 0), (-1, 0), "VN-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0d9488")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(shap_table)
        story.append(Paragraph(
            "Diễn giải SHAP: mức độ mỗi yếu tố kéo xác suất dự đoán lên/xuống so với mức trung "
            "bình của toàn bộ dữ liệu, dựa trên chính mô hình đã huấn luyện — không phải quan hệ "
            "nhân quả y khoa đã được kiểm chứng lâm sàng.", ss["VNSmall"]
        ))
        story.append(Spacer(1, 10))

    # --- Khuyến nghị ---
    if recommendations:
        story.append(Paragraph("Khuyến nghị", ss["VNH2"]))
        for line in recommendations:
            clean = line.replace("**", "").replace("_", "")
            # loại bỏ markdown màu kiểu :color[text]
            import re
            clean = re.sub(r":\w+\[(.*?)\]", r"\1", clean)
            story.append(Paragraph(f"• {clean}", ss["VNBody"]))
        story.append(Spacer(1, 10))

    if similar_patients_summary:
        story.append(Paragraph("Bệnh nhân tương tự", ss["VNH2"]))
        story.append(Paragraph(similar_patients_summary, ss["VNBody"]))
        story.append(Spacer(1, 10))

    story.append(HRFlowable(width="100%", color=colors.HexColor("#E2E8F0")))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Báo cáo được sinh tự động bởi hệ thống dự đoán rủi ro sức khỏe đa bệnh (Y_te_v2). "
        "Mô hình được đánh giá bằng Stratified 5-Fold Cross-Validation. Không dùng để tự chẩn "
        "đoán hoặc tự điều trị.", ss["VNSmall"]
    ))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
