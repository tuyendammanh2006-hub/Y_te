"""Dashboard (revision V2, Phase 10/12): mọi trang chính tải được, không exception, có cảnh báo prototype, Prediction Set tách khỏi xác suất."""
import os
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "main.py")

PAGES = ["🏠 Trang Chủ", "🩺 Đánh Giá Chất Lượng Dữ Liệu", "🩺 Dự Đoán & Giải Thích", "🩸 Sàng Lọc Không Xét Nghiệm",
         "🫀 Bảng Nguy Cơ Chuyển Hóa Tổng Hợp", "🧬 Bệnh Nhân Tương Tự", "🔗 Phân Tích Đồng Mắc", "📊 So Sánh Mô Hình",
         "🔬 Đánh Giá Chuyên Sâu", "🧠 Deep Learning & Embedding", "🎓 Thông Tin Đề Tài"]


def _run(page):
    at = st_testing.AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, [str(e.value)[:200] for e in at.exception]
    at.sidebar.radio[0].set_value(page).run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads_without_exception(page):
    at = _run(page)
    assert not at.exception, f"{page}: {[str(e.value)[:200] for e in at.exception]}"


def test_research_prototype_disclaimer_in_sidebar():
    at = _run("🏠 Trang Chủ")
    texts = " ".join(w.value for w in at.sidebar.warning)
    assert "research prototype, not a medical diagnosis system" in texts


def test_prediction_page_shows_separate_prediction_set_and_coverage_caption():
    at = _run("🩺 Dự Đoán & Giải Thích")
    at.button[0].click().run()
    assert not at.exception
    blob = " ".join([w.value for w in at.warning] + [w.value for w in at.success] + [c.value for c in at.caption])
    assert "Prediction Set" in blob
    assert "Independent-test coverage" in blob
    assert "KHÔNG phải đảm bảo" in blob
    # empty không được hiển thị như negative
    assert "RỖNG" not in blob or "KHÔNG phải 'âm tính'" in blob


def test_advanced_eval_page_labels_exploratory_and_conditional_bootstrap():
    at = _run("🔬 Đánh Giá Chuyên Sâu")
    md = " ".join(m.value for m in at.markdown) + " ".join(w.value for w in at.warning)
    assert "EXPLORATORY" in md
    assert "Conditional OOF Bootstrap" in md
    assert "Split Conformal" in md
