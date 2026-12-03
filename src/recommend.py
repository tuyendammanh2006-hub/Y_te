"""
recommend.py
============
Recommendation Engine - Mục 2.1/6 đề cương: cố tình cài đặt dạng RULE-BASED
có trọng số từ mức độ rủi ro + giá trị lâm sàng của từng chỉ số đầu vào,
KHÔNG tự xưng là "khuyến nghị y khoa" để tránh rủi ro đạo đức/pháp lý đã nêu
trong đề cương (Mục 9 - Rủi ro và phương án xử lý).
"""

def risk_level(prob: float):
    if prob < 0.35:
        return "Thấp", "green"
    elif prob < 0.70:
        return "Trung bình", "orange"
    return "Cao", "red"


def get_recommendations(disease: str, inputs: dict, prob: float):
    level, color = risk_level(prob)
    recs = [
        f"**Mức độ rủi ro:** :{color}[{level} ({prob*100:.1f}%)]",
        "_Lưu ý: đây là khuyến nghị mang tính tham khảo dựa trên thống kê, KHÔNG thay thế chẩn đoán của bác sĩ._",
        "### 📋 Gợi ý hành động cá nhân hóa:",
    ]

    if disease == "hypertension":
        bmi = inputs.get("BMI", 24)
        salt = inputs.get("Salt_Intake", 6)
        smoking = inputs.get("Smoking_Status", "Never")
        stress = inputs.get("Stress_Level", 5)
        sleep = inputs.get("Sleep_Duration", 7)
        systolic = inputs.get("Systolic_BP", 120)

        if prob >= 0.7 or systolic > 140:
            recs.append("- **🥗 Chế độ ăn DASH:** Cắt giảm muối xuống dưới 3g/ngày, tăng rau xanh giàu Kali/Magie.")
        else:
            recs.append("- **🥗 Dinh dưỡng:** Hạn chế đồ ăn mặn/chế biến sẵn để phòng ngừa sớm.")
        if salt and salt > 7:
            recs.append(f"- **🧂 Muối ăn:** Lượng muối ước tính {salt:.1f}g/ngày cao hơn khuyến nghị (<5g/ngày) của WHO.")
        if smoking in ["Current", "Former"]:
            recs.append("- **🚭 Thuốc lá:** Nicotine làm xơ cứng mạch máu; cai thuốc là ưu tiên hàng đầu.")
        if stress and stress >= 7:
            recs.append("- **🧘 Căng thẳng:** Mức stress cao góp phần co mạch; nên thực hành thiền/hít thở sâu 10 phút/ngày.")
        if sleep and sleep < 6:
            recs.append("- **😴 Giấc ngủ:** Ngủ dưới 6 giờ/đêm liên quan đến tăng huyết áp về lâu dài; nên duy trì 7-8 giờ.")
        if bmi and bmi > 25:
            recs.append(f"- **🏃 Cân nặng:** BMI {bmi:.1f} thuộc nhóm thừa cân; mỗi kg giảm được giúp giảm ~1 mmHg huyết áp tâm thu.")

    elif disease == "cardio":
        active = inputs.get("active", 1)
        smoke = inputs.get("smoke", 0)
        ap_hi = inputs.get("ap_hi", 120)

        # SỬA LỖI NGHIÊM TRỌNG (code review): điều kiện cũ `chol >= 2 or prob
        # >= 0.7` khiến hệ thống khẳng định "cholesterol cao" chỉ vì xác suất
        # dự đoán cao — kể cả khi KHÔNG CÓ dữ liệu cholesterol (Track A sàng
        # lọc). Đây là tuyên bố lâm sàng cụ thể dựa trên dữ liệu không tồn
        # tại — nghiêm trọng hơn các trường hợp "im lặng bỏ qua" khác. Nay
        # chỉ đưa khuyến nghị này khi THỰC SỰ có dữ liệu cholesterol/glucose.
        if "cholesterol" in inputs and inputs["cholesterol"] is not None and inputs["cholesterol"] >= 2:
            recs.append("- **🥗 Cholesterol:** Chỉ số cholesterol ở mức cao; ưu tiên chất béo không bão hoà (dầu ô liu, cá), hạn chế mỡ động vật.")
        if "gluc" in inputs and inputs["gluc"] is not None and inputs["gluc"] >= 2:
            recs.append("- **🍬 Đường huyết:** Đường huyết cao hơn bình thường; hạn chế đường tinh luyện, theo dõi HbA1c định kỳ.")
        if not active:
            recs.append("- **🏃 Vận động:** Hiện chưa hoạt động thể chất thường xuyên; khuyến nghị tối thiểu 150 phút cardio nhẹ/tuần nếu không có chống chỉ định.")
        else:
            recs.append("- **🏃 Vận động:** Duy trì thói quen vận động hiện tại, tăng dần cường độ có kiểm soát.")
        if smoke:
            recs.append("- **🚭 Thuốc lá:** Là yếu tố nguy cơ tim mạch hàng đầu có thể thay đổi được; nên có kế hoạch cai thuốc.")
        if ap_hi and ap_hi > 140:
            recs.append(f"- **🩺 Huyết áp:** Huyết áp tâm thu {ap_hi:.0f} mmHg cao; nên đo lại nhiều lần và thăm khám nếu duy trì.")
        if "cholesterol" not in inputs:
            recs.append("_Lưu ý: đây là kết quả Track A (sàng lọc) — không có dữ liệu cholesterol/glucose nên không đưa khuyến nghị liên quan đến các chỉ số này._")

    elif disease == "diabetes":
        bmi = inputs.get("bmi", 24)
        smoking = inputs.get("smoking_history", "never")

        # SỬA LỖI (code review): trước đây dùng inputs.get("HbA1c_level", 5.5)
        # và inputs.get("blood_glucose_level", 100) — cùng lỗi fragility như
        # nhánh hypertension_nhanes bên dưới: nếu gọi từ Track A (sàng lọc,
        # không có 2 cột này), giá trị mặc định vô tình che giấu việc thiếu
        # dữ liệu. Nay kiểm tra khoá có THỰC SỰ tồn tại trước khi khuyến nghị.
        if "HbA1c_level" in inputs and inputs["HbA1c_level"] is not None:
            hba1c = inputs["HbA1c_level"]
            if hba1c >= 6.5:
                recs.append(f"- **🩺 HbA1c:** Chỉ số {hba1c:.1f}% đã ở ngưỡng chẩn đoán đái tháo đường theo ADA; cần xét nghiệm xác nhận tại cơ sở y tế.")
            elif hba1c >= 5.7:
                recs.append(f"- **🩺 HbA1c:** Chỉ số {hba1c:.1f}% thuộc vùng tiền đái tháo đường; nên tái khám 6 tháng/lần.")
        if "blood_glucose_level" in inputs and inputs["blood_glucose_level"] is not None and inputs["blood_glucose_level"] > 125:
            recs.append("- **🥗 Đường huyết đói:** Trên ngưỡng bình thường; giảm tinh bột hấp thu nhanh, tăng chất xơ.")
        if bmi and bmi > 25:
            recs.append(f"- **🏃 Cân nặng:** BMI {bmi:.1f}; giảm 5-7% trọng lượng cơ thể giúp cải thiện đáng kể độ nhạy insulin.")
        if smoking in ["current", "former", "ever", "not current"]:
            recs.append("- **🚭 Thuốc lá:** Có tiền sử hút thuốc; thuốc lá làm tăng đề kháng insulin.")
        if "HbA1c_level" not in inputs:
            recs.append("_Lưu ý: đây là kết quả Track A (sàng lọc) — không có dữ liệu HbA1c/đường huyết nên không đưa khuyến nghị liên quan đến các chỉ số này._")

    elif disease == "hypertension_nhanes":
        bmi = inputs.get("BMI", 25)
        smoke = inputs.get("Smoke100n", "Non-Smoker")
        phys_active = inputs.get("PhysActive", "Yes")
        sleep_hrs = inputs.get("SleepHrsNight", 7)

        if bmi and bmi > 30:
            recs.append(f"- **🏃 Cân nặng:** BMI {bmi:.1f} thuộc nhóm béo phì; giảm cân là can thiệp lối sống hiệu quả nhất để giảm huyết áp.")
        elif bmi and bmi > 25:
            recs.append(f"- **🏃 Cân nặng:** BMI {bmi:.1f} thừa cân; nên kết hợp vận động và chế độ ăn giảm muối.")
        # SỬA LỖI (code review): trước đây dùng inputs.get("TotChol", 5.0) —
        # nếu gọi từ Track A (sàng lọc, không có TotChol), giá trị mặc định
        # 5.0 vô tình che giấu việc thiếu dữ liệu thay vì báo rõ. Nay kiểm
        # tra khoá "TotChol" có THỰC SỰ tồn tại trong input hay không trước
        # khi đưa ra khuyến nghị liên quan đến xét nghiệm máu.
        if "TotChol" in inputs and inputs["TotChol"] is not None and inputs["TotChol"] > 5.2:
            recs.append("- **🥗 Cholesterol:** Cholesterol toàn phần cao hơn khuyến nghị; ưu tiên chất béo không bão hoà.")
        if smoke == "Smoker":
            recs.append("- **🚭 Thuốc lá:** Là yếu tố nguy cơ tim mạch/huyết áp hàng đầu có thể thay đổi được.")
        if phys_active == "No":
            recs.append("- **🏃 Vận động:** Chưa vận động thường xuyên; khuyến nghị tối thiểu 150 phút/tuần nếu không có chống chỉ định.")
        if sleep_hrs and sleep_hrs < 6:
            recs.append("- **😴 Giấc ngủ:** Ngủ dưới 6 giờ/đêm liên quan đến tăng huyết áp về lâu dài.")
        if "TotChol" not in inputs:
            recs.append("_Lưu ý: đây là kết quả Track A (sàng lọc) — không có dữ liệu cholesterol nên không đưa khuyến nghị liên quan đến chỉ số này._")
        recs.append("_Lưu ý: mô hình này dự đoán nguy cơ từ yếu tố lối sống, KHÔNG dùng huyết áp làm đầu vào — nên xem đây là công cụ tầm soát sớm, không thay thế đo huyết áp trực tiếp._")

    return recs
