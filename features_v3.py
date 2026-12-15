
import re
import html
import numpy as np

from scipy.sparse import csr_matrix


# ==========================================
# 1. TIỀN XỬ LÝ NHẸ
# ==========================================

def light_clean(text):

    if text is None:
        return ""

    text = str(text)

    # Giải mã ký tự HTML
    text = html.unescape(text)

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
        text,
        flags=re.IGNORECASE
    )

    # Chuẩn hóa khoảng trắng
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


def light_clean_batch(texts):

    return [
        light_clean(text)
        for text in texts
    ]


# ==========================================
# 2. TRÍCH XUẤT PHONG CÁCH VIẾT
# ==========================================

def stylometric_one(text):

    text = str(text)

    # Tách từ
    words = re.findall(
        r"\b\w+\b",
        text
    )

    # Tách câu gần đúng
    sentences = [
        sentence.strip()
        for sentence in re.split(
            r"[.!?]+",
            text
        )
        if sentence.strip()
    ]

    char_count = len(text)

    word_count = len(words)

    sentence_count = len(sentences)

    # Tránh chia cho 0
    safe_chars = max(char_count, 1)

    safe_words = max(word_count, 1)

    safe_sentences = max(
        sentence_count,
        1
    )

    # Số lượng từ khác nhau
    unique_words = len(
        set(word.lower() for word in words)
    )

    # Độ dài từ trung bình
    avg_word_length = (
        sum(len(word) for word in words)
        / safe_words
    )

    # Độ dài câu trung bình
    avg_sentence_length = (
        word_count / safe_sentences
    )

    # Tỷ lệ đa dạng từ vựng
    lexical_diversity = (
        unique_words / safe_words
    )

    # Tỷ lệ lặp từ
    repetition_ratio = (
        (word_count - unique_words)
        / safe_words
    )

    # Tỷ lệ chữ in hoa
    uppercase_ratio = (
        sum(c.isupper() for c in text)
        / safe_chars
    )

    # Tỷ lệ chữ số
    digit_ratio = (
        sum(c.isdigit() for c in text)
        / safe_chars
    )

    # Tỷ lệ dấu câu
    punctuation_ratio = (
        sum(
            c in ".,!?;:'\"-()"
            for c in text
        )
        / safe_chars
    )

    # Tỷ lệ các từ dài từ 7 ký tự
    long_word_ratio = (
        sum(len(w) >= 7 for w in words)
        / safe_words
    )

    # Tỷ lệ các từ ngắn
    short_word_ratio = (
        sum(len(w) <= 3 for w in words)
        / safe_words
    )

    # Tỷ lệ dấu chấm than
    exclamation_ratio = (
        text.count("!")
        / safe_chars
    )

    # Tỷ lệ dấu hỏi
    question_ratio = (
        text.count("?")
        / safe_chars
    )

    # Tỷ lệ dấu phẩy
    comma_ratio = (
        text.count(",")
        / safe_chars
    )

    # Trả về vector đặc trưng
    return [

        np.log1p(char_count),

        np.log1p(word_count),

        np.log1p(sentence_count),

        avg_word_length,

        avg_sentence_length,

        lexical_diversity,

        repetition_ratio,

        uppercase_ratio,

        digit_ratio,

        punctuation_ratio,

        long_word_ratio,

        short_word_ratio,

        exclamation_ratio,

        question_ratio,

        comma_ratio

    ]


# ==========================================
# 3. TRÍCH XUẤT NHIỀU VĂN BẢN
# ==========================================

def stylometric_batch(texts):

    rows = [
        stylometric_one(text)
        for text in texts
    ]

    return csr_matrix(
        np.asarray(
            rows,
            dtype=np.float32
        ).reshape(-1, 15)
    )


FEATURE_NAMES = [

    "log_char_count",

    "log_word_count",

    "log_sentence_count",

    "avg_word_length",

    "avg_sentence_length",

    "lexical_diversity",

    "repetition_ratio",

    "uppercase_ratio",

    "digit_ratio",

    "punctuation_ratio",

    "long_word_ratio",

    "short_word_ratio",

    "exclamation_ratio",

    "question_ratio",

    "comma_ratio"

]
