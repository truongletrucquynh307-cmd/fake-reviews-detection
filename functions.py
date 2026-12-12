
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import clean_review


# ==================================================
# 1. QUY ĐỊNH NHÃN
# ==================================================

LABEL_NAMES = {
    0: "OR",
    1: "CG"
}


# ==================================================
# 2. KIỂM TRA MỘT ĐÁNH GIÁ
# ==================================================

def predict_one(review, model):

    # Làm sạch văn bản
    cleaned = clean_review(review)

    # Kiểm tra nội dung rỗng
    if not cleaned.strip():

        return "Không đủ nội dung"

    # Kiểm tra văn bản có đặc trưng mà mô hình biết không
    vector = model.named_steps["tfidf"].transform(
        [cleaned]
    )

    if vector.nnz == 0:

        return "Không đủ đặc trưng"

    # Dự đoán bằng Pipeline
    prediction = model.predict(
        [cleaned]
    )[0]

    # Chuyển nhãn số thành chữ
    return LABEL_NAMES.get(
        prediction,
        "Không xác định"
    )


# ==================================================
# 3. TÌM CỘT CHỨA ĐÁNH GIÁ
# ==================================================

def find_text_column(data):

    candidates = [
        "text_",
        "text",
        "review",
        "review_text",
        "content"
    ]

    columns = {

        str(col).strip().lower(): col

        for col in data.columns

    }

    for candidate in candidates:

        if candidate in columns:

            return columns[candidate]

    return None


# ==================================================
# 4. KIỂM TRA NHIỀU ĐÁNH GIÁ
# ==================================================

def predict_batch(data, text_column, model):

    # Sao chép dữ liệu để không sửa file gốc
    output = data.copy().reset_index(drop=True)

    # Giới hạn số dòng để tránh quá tải
    if len(output) > 10000:

        raise ValueError(
            "Chỉ hỗ trợ tối đa 10.000 đánh giá mỗi lần."
        )

    # Làm sạch toàn bộ nội dung
    cleaned = output[text_column].apply(
        clean_review
    )

    # Kiểm tra dòng hợp lệ
    valid_mask = cleaned.str.strip().ne("")

    # Tạo cột kết quả
    output["predicted_label"] = (
        "Không đủ nội dung"
    )

    if valid_mask.any():

        valid_reviews = cleaned[
            valid_mask
        ]

        # Chuyển văn bản thành vector
        vectors = model.named_steps[
            "tfidf"
        ].transform(
            valid_reviews.tolist()
        )

        # Kiểm tra vector có đặc trưng khác 0
        known_mask = (
            vectors.getnnz(axis=1) > 0
        )

        valid_indices = valid_reviews.index

        # Đánh dấu các dòng không có đặc trưng
        output.loc[
            valid_indices[~known_mask],
            "predicted_label"
        ] = "Không đủ đặc trưng"

        # Dự đoán những dòng hợp lệ
        if known_mask.any():

            predictions = model.predict(
                valid_reviews.iloc[
                    np.flatnonzero(known_mask)
                ].tolist()
            )

            output.loc[
                valid_indices[known_mask],
                "predicted_label"
            ] = [

                LABEL_NAMES.get(
                    value,
                    "Không xác định"
                )

                for value in predictions

            ]

    return output


# ==================================================
# 5. CHUẨN HÓA ĐỂ KIỂM TRA TRÙNG LẶP
# ==================================================

def normalize_for_duplicate(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Loại bỏ URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Loại bỏ dấu câu
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Loại bỏ khoảng trắng thừa
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==================================================
# 6. PHÁT HIỆN ĐÁNH GIÁ TRÙNG LẶP
# ==================================================

def detect_duplicates(
    reviews,
    threshold=0.85
):

    reviews = pd.Series(
        reviews
    ).reset_index(drop=True)

    if len(reviews) > 2000:

        raise ValueError(
            "Chỉ hỗ trợ tối đa 2.000 đánh giá mỗi lần."
        )

    normalized = reviews.apply(
        normalize_for_duplicate
    )

    # Tạo bảng kết quả
    result = pd.DataFrame({

        "duplicate_status":
            "Không phát hiện trùng lặp",

        "similar_to":
            pd.Series(
                [pd.NA] * len(reviews),
                dtype="Int64"
            ),

        "similarity": 0.0

    }, index=reviews.index)

    # Đánh dấu dòng rỗng
    result.loc[
        normalized.eq(""),
        "duplicate_status"
    ] = "Không đủ nội dung"

    # Phát hiện trùng lặp chính xác
    for text, group in normalized.groupby(normalized):

        if text == "" or len(group) < 2:
            continue

        indices = group.index.tolist()

        for i in indices:

            other = next(
                j for j in indices
                if j != i
            )

            result.loc[
                i,
                "duplicate_status"
            ] = "Trùng lặp chính xác"

            result.loc[
                i,
                "similar_to"
            ] = other + 1

            result.loc[
                i,
                "similarity"
            ] = 1.0

    # Không cần so sánh nếu ít hơn 2 dòng
    if len(reviews) < 2:

        return result

    # TF-IDF theo cụm ký tự
    vectorizer = TfidfVectorizer(

        analyzer="char",

        ngram_range=(3, 5)

    )

    try:

        matrix = vectorizer.fit_transform(
            normalized
        )

    except ValueError:

        return result

    # Tính độ tương đồng
    similarity_matrix = cosine_similarity(
        matrix
    )

    # Không so sánh với chính mình
    np.fill_diagonal(
        similarity_matrix,
        -1
    )

    # Tìm đánh giá gần giống nhất
    for i in range(len(reviews)):

        if normalized.iloc[i] == "":
            continue

        if result.loc[
            i,
            "duplicate_status"
        ] == "Trùng lặp chính xác":

            continue

        scores = similarity_matrix[i]

        best_index = int(
            np.argmax(scores)
        )

        best_score = float(
            scores[best_index]
        )

        if best_score >= threshold:

            result.loc[
                i,
                "duplicate_status"
            ] = "Gần trùng lặp"

            result.loc[
                i,
                "similar_to"
            ] = best_index + 1

            result.loc[
                i,
                "similarity"
            ] = round(best_score, 4)

    return result
