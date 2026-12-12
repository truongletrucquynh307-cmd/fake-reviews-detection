
import re
import json
import pandas as pd

from pathlib import Path
from nltk.stem import SnowballStemmer


# Xác định thư mục chứa file Python
BASE_DIR = Path(__file__).resolve().parent


# Đọc danh sách stopwords đã lưu
with open(
    BASE_DIR / "stopwords.json",
    "r",
    encoding="utf-8"
) as file:

    STOP_WORDS = set(
        json.load(file)
    )


# Khởi tạo Snowball Stemmer
stemmer = SnowballStemmer("english")


def clean_review(text):
    """
    Làm sạch đánh giá tiếng Anh.
    Sử dụng cùng logic với notebook huấn luyện.
    """

    # Kiểm tra dữ liệu thiếu
    if pd.isna(text):
        return ""

    # Chuyển về chữ thường
    text = str(text).lower()

    # Loại bỏ thẻ HTML
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Loại bỏ URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Chỉ lấy các chữ cái tiếng Anh
    tokens = re.findall(
        r"[a-z]+",
        text
    )

    # Loại bỏ stopwords và thực hiện stemming
    cleaned_tokens = [

        stemmer.stem(word)

        for word in tokens

        if word not in STOP_WORDS
        and len(word) > 1

    ]

    # Ghép các từ thành chuỗi
    return " ".join(cleaned_tokens)
