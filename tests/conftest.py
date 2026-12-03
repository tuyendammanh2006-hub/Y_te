import os
import sys

# Thêm src/ vào path để các test có thể import trực tiếp các module của dự án
SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, SRC_DIR)
