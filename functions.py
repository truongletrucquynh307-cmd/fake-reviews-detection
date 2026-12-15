import json
import re
import html

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.metrics.pairwise import (
    cosine_similarity
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

CONFIG_PATH = BASE_DIR / "model_config.json"

with open(
    CONFIG_PATH,
    "r",
    encoding="utf-8"
) as file:

    CONFIG = json.load(file)


DEFAULT_THRESHOLD = float(
    CONFIG["decision_threshold"]
)

MAX_CSV_ROWS = int(
    CONFIG.get("max_csv_rows", 100000)
)

DEFAULT_BATCH_SIZE = int(
    CONFIG.get("batch_size", 1000)
)

DEFAULT_DUPLICATE_THRESHOLD = float(
    CONFIG.get("duplicate_threshold", 0.85)
)

LABEL_NAMES = {
    0: "OR",
    1: "CG"
}


# ==========================================
# 2. TÌM CỘT CHỨA ĐÁNH GIÁ
# ==========================================

def find_text_column(data):

    candidates = [
        "review",
        "text_",
        "text",
        "review_text",
        "content",
        "comment"
    ]

    columns = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    for name in candidates:

        if name in columns:
            return columns[name]

    return None


# ==========================================
# 3. PHÂN LOẠI NHIỀU ĐÁNH GIÁ
# ==========================================

def predict_batch(
    data,
    text_column,
    model,
    batch_size=DEFAULT_BATCH_SIZE,
    progress_callback=None,
    threshold=DEFAULT_THRESHOLD
):

    if text_column not in data.columns:
        raise ValueError(
            "Không tìm thấy cột đánh giá."
        )

    if batch_size <= 0:
        raise ValueError(
            "Kích thước lô phải lớn hơn 0."
        )

    if not np.isfinite(threshold):
        raise ValueError(
            "Ngưỡng quyết định không hợp lệ."
        )

    if list(model.classes_) != [0, 1]:
        raise ValueError(
            "Nhãn mô hình không đúng quy ước."
        )

    output = data.copy().reset_index(
        drop=True
    )

    total = len(output)

    if total > MAX_CSV_ROWS:

        raise ValueError(
            f"Chỉ hỗ trợ tối đa "
            f"{MAX_CSV_ROWS:,} đánh giá."
        )

    # Khởi tạo các cột kết quả
    output["predicted_label"] = (
        "Không đủ nội dung"
    )

    output["decision_score"] = np.nan

    # Xử lý theo từng lô
    for start in range(
        0,
        total,
        batch_size
    ):

        end = min(
            start + batch_size,
            total
        )

        batch = (
            output.iloc[start:end][text_column]
            .fillna("")
            .astype(str)
        )

        # Bước 1: Tiền xử lý nhẹ
        cleaned = model.named_steps[
            "preprocess"
        ].transform(batch)

        # Bước 2: Trích xuất đặc trưng
        vectors = model.named_steps[
            "features"
        ].transform(cleaned)

        # Kiểm tra nội dung rỗng
        nonempty = np.array([
            bool(text.strip())
            for text in cleaned
        ])

        # Kiểm tra vector có đặc trưng
        known = (
            vectors.getnnz(axis=1) > 0
        )

        valid = nonempty & known

        # Đánh dấu mẫu không đủ đặc trưng
        invalid_positions = (
            start
            + np.flatnonzero(
                nonempty & ~known
            )
        )

        output.loc[
            invalid_positions,
            "predicted_label"
        ] = "Không đủ đặc trưng"

        # Bước 3: Tính điểm quyết định
        if valid.any():

            scores = model.named_steps[
                "classifier"
            ].decision_function(
                vectors[valid]
            )

            # Bước 4: Áp dụng ngưỡng
            predictions = (
                scores > threshold
            ).astype(int)

            positions = (
                start
                + np.flatnonzero(valid)
            )

            output.loc[
                positions,
                "predicted_label"
            ] = [
                LABEL_NAMES[value]
                for value in predictions
            ]

            output.loc[
                positions,
                "decision_score"
            ] = scores

        # Cập nhật tiến độ
        if progress_callback is not None:

            progress_callback(
                end,
                total
            )

    return output


# ==========================================
# 4. PHÂN LOẠI MỘT ĐÁNH GIÁ
# ==========================================

def predict_one(
    review,
    model,
    threshold=DEFAULT_THRESHOLD
):

    sample = pd.DataFrame({
        "review": [review]
    })

    result = predict_batch(
        sample,
        "review",
        model,
        batch_size=1,
        threshold=threshold
    )

    row = result.iloc[0]

    score = row["decision_score"]

    return {
        "label": row["predicted_label"],

        "score": (
            float(score)
            if pd.notna(score)
            else None
        ),

        "threshold": threshold
    }


# ==========================================
# 5. CHUẨN HÓA VĂN BẢN PHÁT HIỆN TRÙNG
# ==========================================

def normalize_for_duplicate(text):

    if pd.isna(text):
        return ""

    text = html.unescape(str(text))

    text = text.lower()

    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==========================================
# 6. PHÁT HIỆN ĐÁNH GIÁ TRÙNG LẶP
# ==========================================

def detect_duplicates(
    data,
    text_column,
    threshold=DEFAULT_DUPLICATE_THRESHOLD
):

    if text_column not in data.columns:
        raise ValueError(
            "Không tìm thấy cột đánh giá."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Ngưỡng tương đồng phải từ 0 đến 1."
        )

    if len(data) > 2000:

        raise ValueError(
            "Chức năng phát hiện trùng lặp "
            "chỉ hỗ trợ tối đa 2.000 đánh giá."
        )

    output = data.copy().reset_index(
        drop=True
    )

    columns = [
        "row_1",
        "row_2",
        "review_1",
        "review_2",
        "similarity",
        "duplicate_type"
    ]

    cleaned = output[text_column].apply(
        normalize_for_duplicate
    )

    valid = cleaned.ne("")

    valid_indices = (
        cleaned[valid].index.to_numpy()
    )

    valid_texts = cleaned[valid].tolist()

    if len(valid_texts) < 2:

        return pd.DataFrame(
            columns=columns
        )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+\b"
    )

    vectors = vectorizer.fit_transform(
        valid_texts
    )

    similarities = cosine_similarity(
        vectors
    )

    pairs = []

    for i in range(len(valid_texts)):

        for j in range(
            i + 1,
            len(valid_texts)
        ):

            score = float(
                similarities[i, j]
            )

            exact = (
                valid_texts[i]
                == valid_texts[j]
            )

            if exact or score >= threshold:

                row_1 = valid_indices[i]
                row_2 = valid_indices[j]

                pairs.append({

                    "row_1": int(row_1 + 1),

                    "row_2": int(row_2 + 1),

                    "review_1": output.loc[
                        row_1,
                        text_column
                    ],

                    "review_2": output.loc[
                        row_2,
                        text_column
                    ],

                    "similarity": (
                        1.0 if exact else score
                    ),

                    "duplicate_type": (
                        "Trùng chính xác"
                        if exact
                        else "Gần trùng"
                    )

                })

    result = pd.DataFrame(
        pairs,
        columns=columns
    )

    if not result.empty:

        result = result.sort_values(
            "similarity",
            ascending=False
        ).reset_index(drop=True)

    return result


# ==========================================
# 7. ĐÁNH GIÁ KẾT QUẢ CÓ NHÃN THỰC TẾ
# ==========================================

def evaluate_predictions(
    data,
    actual_column="actual_label",
    predicted_column="predicted_label"
):

    if actual_column not in data.columns:

        raise ValueError(
            "Không tìm thấy nhãn thực tế."
        )

    if predicted_column not in data.columns:

        raise ValueError(
            "Không tìm thấy nhãn dự đoán."
        )

    mapping = {
        "OR": "OR",
        "CG": "CG",
        "0": "OR",
        "1": "CG",
        "0.0": "OR",
        "1.0": "CG",
        "HUMAN": "OR",
        "LLM": "CG"
    }

    actual = (
        data[actual_column]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(mapping)
    )

    predicted = (
        data[predicted_column]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    known_actual = actual.isin(
        ["OR", "CG"]
    )

    classified = predicted.isin(
        ["OR", "CG"]
    )

    valid = known_actual & classified

    if not valid.any():

        raise ValueError(
            "Không có mẫu hợp lệ để đánh giá."
        )

    y_true = actual[valid]

    y_pred = predicted[valid]

    known_count = int(
        known_actual.sum()
    )

    metrics = {

        "Total": len(data),

        "Known_Actual": known_count,

        "Evaluated": int(valid.sum()),

        "Coverage": (
            classified.mean()
        ),

        "Accuracy": accuracy_score(
            y_true,
            y_pred
        ),

        "Balanced_Accuracy": (
            balanced_accuracy_score(
                y_true,
                y_pred
            )
            if y_true.nunique() == 2
            else np.nan
        ),

        "Precision_CG": precision_score(
            y_true,
            y_pred,
            pos_label="CG",
            zero_division=0
        ),

        "Recall_CG": recall_score(
            y_true,
            y_pred,
            pos_label="CG",
            zero_division=0
        ),

        "Recall_OR": recall_score(
            y_true,
            y_pred,
            pos_label="OR",
            zero_division=0
        ),

        "F1_CG": f1_score(
            y_true,
            y_pred,
            pos_label="CG",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_true,
            y_pred,
            labels=["OR", "CG"],
            average="macro",
            zero_division=0
        ),

        "Overall_Correct_Rate": (
            (actual[known_actual]
             == predicted[known_actual]).sum()
            / known_count
        )

    }

    return metrics