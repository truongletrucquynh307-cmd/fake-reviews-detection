
import hashlib
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

from functions import (
    predict_one,
    predict_batch,
    find_text_column,
    detect_duplicates
)


# ==================================================
# 1. CẤU HÌNH WEBSITE
# ==================================================

st.set_page_config(

    page_title="Fake Reviews Detection",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded"

)

BASE_DIR = Path(__file__).resolve().parent


# ==================================================
# 2. TẢI MÔ HÌNH
# ==================================================

@st.cache_resource
def load_model():

    return joblib.load(
        BASE_DIR / "best_model.joblib"
    )


try:

    model = load_model()

except Exception as error:

    st.error(
        f"Không thể tải mô hình: {error}"
    )

    st.stop()


# ==================================================
# 3. HÀM ĐỌC FILE CSV
# ==================================================

def read_csv_file(uploaded_file):

    try:

        uploaded_file.seek(0)

        return pd.read_csv(

            uploaded_file,

            encoding="utf-8-sig"

        )

    except UnicodeDecodeError:

        uploaded_file.seek(0)

        return pd.read_csv(

            uploaded_file,

            encoding="latin-1"

        )


# ==================================================
# 4. HÀM TẢI FILE KẾT QUẢ
# ==================================================

def download_csv(data, filename):

    csv_bytes = data.to_csv(

        index=False

    ).encode("utf-8-sig")

    st.download_button(

        label="Tải file kết quả CSV",

        data=csv_bytes,

        file_name=filename,

        mime="text/csv"

    )


# ==================================================
# 5. TẠO MENU
# ==================================================

st.sidebar.title(
    "🛡️ Fake Reviews"
)

st.sidebar.caption(
    "Machine Learning & NLP"
)

page = st.sidebar.radio(

    "Chọn chức năng",

    [

        "Trang chủ",

        "Kiểm tra đánh giá",

        "Phân tích CSV",

        "Phát hiện trùng lặp",

        "Đánh giá mô hình",

        "Giới thiệu"

    ]

)

st.sidebar.divider()

st.sidebar.success(
    "Mô hình đã được tải"
)

st.sidebar.caption(
    "Chủ đề 4: Protecting the Consumer Web"
)


# ==================================================
# 6. TRANG CHỦ
# ==================================================

if page == "Trang chủ":

    st.title(
        "🛡️ Fake Reviews Detection"
    )

    st.subheader(
        "Hệ thống phân tích đánh giá sản phẩm"
    )

    st.write(
        """
        Ứng dụng sử dụng học máy và xử lý ngôn ngữ
        tự nhiên để phân biệt đánh giá gốc và đánh giá
        do máy tạo.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Thuật toán thử nghiệm",
        3
    )

    col2.metric(
        "Nhãn phân loại",
        2
    )

    col3.metric(
        "Chức năng phân tích",
        3
    )

    st.divider()

    st.subheader("Các chức năng chính")

    st.markdown(
        """
        - Kiểm tra một đánh giá.
        - Phân loại nhiều đánh giá từ file CSV.
        - Phát hiện đánh giá trùng lặp.
        - Hiển thị kết quả đánh giá mô hình.
        - So sánh test nội bộ và dữ liệu độc lập.
        """
    )

    st.info(
        """
        Hệ thống tập trung vào đánh giá tiếng Anh.
        Kết quả dự đoán chỉ mang tính tham khảo,
        không phải bằng chứng xác minh gian lận.
        """
    )


# ==================================================
# 7. KIỂM TRA MỘT ĐÁNH GIÁ
# ==================================================

elif page == "Kiểm tra đánh giá":

    st.title(
        "Kiểm tra một đánh giá"
    )

    review = st.text_area(

        "Nhập nội dung đánh giá tiếng Anh",

        height=200,

        placeholder=(
            "This product works perfectly..."
        )

    )

    st.caption(
        f"Số ký tự: {len(review)}"
    )

    if st.button(
        "Phân tích đánh giá",
        type="primary"
    ):

        if not review.strip():

            st.warning(
                "Vui lòng nhập nội dung đánh giá."
            )

        else:

            with st.spinner(
                "Đang phân tích..."
            ):

                result = predict_one(
                    review,
                    model
                )

            st.subheader(
                "Kết quả phân loại"
            )

            if result == "OR":

                st.success(
                    "OR - Có đặc điểm của đánh giá gốc"
                )

            elif result == "CG":

                st.warning(
                    "CG - Có đặc điểm của đánh giá do máy tạo"
                )

            else:

                st.info(result)

            st.caption(
                "Kết quả là dự đoán của mô hình."
            )


# ==================================================
# 8. PHÂN TÍCH FILE CSV
# ==================================================

elif page == "Phân tích CSV":

    st.title(
        "Phân tích nhiều đánh giá"
    )

    uploaded_file = st.file_uploader(

        "Tải file CSV",

        type=["csv"],

        key="classification_file"

    )

    if uploaded_file is not None:

        try:

            data = read_csv_file(
                uploaded_file
            )

            if data.empty:

                st.warning(
                    "File không có dữ liệu."
                )

                st.stop()

            st.write(
                "Số đánh giá:",
                len(data)
            )

            st.dataframe(
                data.head(10)
            )

            columns = data.columns.tolist()

            detected = find_text_column(data)

            selected_index = (

                columns.index(detected)

                if detected in columns

                else 0

            )

            text_column = st.selectbox(

                "Chọn cột nội dung đánh giá",

                columns,

                index=selected_index

            )

            # Xác định file đang sử dụng
            source = (

                hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest(),

                text_column

            )

            if st.button(
                "Bắt đầu phân loại",
                type="primary"
            ):

                with st.spinner(
                    "Đang phân loại..."
                ):

                    result = predict_batch(

                        data,

                        text_column,

                        model

                    )

                st.session_state[
                    "classification_result"
                ] = result

                st.session_state[
                    "classification_source"
                ] = source

            if st.session_state.get(
                "classification_source"
            ) == source:

                result = st.session_state[
                    "classification_result"
                ]

                total = len(result)

                or_count = int(
                    (result["predicted_label"] == "OR").sum()
                )

                cg_count = int(
                    (result["predicted_label"] == "CG").sum()
                )

                invalid_count = (
                    total - or_count - cg_count
                )

                col1, col2, col3, col4 = st.columns(4)

                col1.metric(
                    "Tổng đánh giá",
                    total
                )

                col2.metric(
                    "OR",
                    or_count
                )

                col3.metric(
                    "CG",
                    cg_count
                )

                col4.metric(
                    "Không phân loại",
                    invalid_count
                )

                st.subheader(
                    "Biểu đồ kết quả"
                )

                st.bar_chart(

                    result["predicted_label"]
                    .value_counts()

                )

                st.subheader(
                    "Bảng kết quả"
                )

                st.dataframe(result)

                download_csv(

                    result,

                    "review_predictions.csv"

                )

        except Exception as error:

            st.error(
                f"Lỗi xử lý file: {error}"
            )


# ==================================================
# 9. PHÁT HIỆN TRÙNG LẶP
# ==================================================

elif page == "Phát hiện trùng lặp":

    st.title(
        "Phát hiện đánh giá trùng lặp"
    )

    st.write(
        """
        Sử dụng TF-IDF và Cosine Similarity để
        phát hiện nội dung giống nhau hoặc gần giống nhau.
        """
    )

    threshold = st.slider(

        "Ngưỡng tương đồng",

        min_value=0.50,

        max_value=1.00,

        value=0.85,

        step=0.05

    )

    st.caption(
        f"Ngưỡng hiện tại: {threshold:.0%}"
    )

    uploaded_file = st.file_uploader(

        "Tải file CSV (tối đa 2.000 dòng)",

        type=["csv"],

        key="duplicate_file"

    )

    if uploaded_file is not None:

        try:

            data = read_csv_file(
                uploaded_file
            )

            if data.empty:

                st.warning(
                    "File không có dữ liệu."
                )

                st.stop()

            columns = data.columns.tolist()

            detected = find_text_column(data)

            text_column = st.selectbox(

                "Chọn cột nội dung",

                columns,

                index=(

                    columns.index(detected)

                    if detected in columns

                    else 0

                )

            )

            source = (

                hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest(),

                text_column,

                threshold

            )

            if st.button(
                "Kiểm tra trùng lặp",
                type="primary"
            ):

                with st.spinner(
                    "Đang tính độ tương đồng..."
                ):

                    duplicate_result = detect_duplicates(

                        data[text_column],

                        threshold=threshold

                    )

                    result = data.copy().reset_index(
                        drop=True
                    )

                    result["row_number"] = (
                        result.index + 1
                    )

                    for column in duplicate_result.columns:

                        result[column] = (
                            duplicate_result[column]
                        )

                st.session_state[
                    "duplicate_result"
                ] = result

                st.session_state[
                    "duplicate_source"
                ] = source

            if st.session_state.get(
                "duplicate_source"
            ) == source:

                result = st.session_state[
                    "duplicate_result"
                ]

                exact_count = int(

                    (
                        result["duplicate_status"]
                        == "Trùng lặp chính xác"
                    ).sum()

                )

                near_count = int(

                    (
                        result["duplicate_status"]
                        == "Gần trùng lặp"
                    ).sum()

                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Tổng đánh giá",
                    len(result)
                )

                col2.metric(
                    "Trùng lặp chính xác",
                    exact_count
                )

                col3.metric(
                    "Gần trùng lặp",
                    near_count
                )

                st.bar_chart(

                    result["duplicate_status"]
                    .value_counts()

                )

                st.dataframe(result)

                download_csv(

                    result,

                    "duplicate_results.csv"

                )

                st.warning(
                    """
                    Trùng lặp là dấu hiệu cần xem xét thêm,
                    không phải bằng chứng chắc chắn
                    của hành vi gian lận.
                    """
                )

        except Exception as error:

            st.error(
                f"Lỗi kiểm tra trùng lặp: {error}"
            )


# ==================================================
# 10. ĐÁNH GIÁ MÔ HÌNH
# ==================================================

elif page == "Đánh giá mô hình":

    st.title(
        "Kết quả đánh giá mô hình"
    )

    tab1, tab2, tab3 = st.tabs([

        "So sánh ba mô hình",

        "Dữ liệu độc lập",

        "Báo cáo phân loại"

    ])


    # ----------------------------------------------
    # TAB 1: SO SÁNH BA MÔ HÌNH
    # ----------------------------------------------

    with tab1:

        metrics_path = (
            BASE_DIR / "model_comparison.csv"
        )

        if metrics_path.exists():

            metrics = pd.read_csv(
                metrics_path
            )

            st.subheader(
                "Bảng so sánh thuật toán"
            )

            st.dataframe(metrics)

            metric_columns = [

                column for column in [

                    "Accuracy",

                    "Precision_Fake",

                    "Recall_Fake",

                    "F1_Fake"

                ]

                if column in metrics.columns

            ]

            if (
                "Model" in metrics.columns
                and metric_columns
            ):

                st.bar_chart(

                    metrics.set_index("Model")[
                        metric_columns
                    ]

                )

        else:

            st.info(
                "Chưa có file model_comparison.csv."
            )

        confusion_path = (
            BASE_DIR / "confusion_matrix.png"
        )

        if confusion_path.exists():

            st.subheader(
                "Confusion Matrix - Internal Test"
            )

            st.image(
                str(confusion_path)
            )


    # ----------------------------------------------
    # TAB 2: ĐÁNH GIÁ DỮ LIỆU ĐỘC LẬP
    # ----------------------------------------------

    with tab2:

        st.subheader(
            "So sánh khả năng tổng quát hóa"
        )

        st.write(
            """
            Mô hình được kiểm tra thêm trên dataset
            gesis/human-ai-review-deception.
            """
        )

        st.markdown(
            "[Xem dataset trên Hugging Face]"
            "(https://huggingface.co/datasets/"
            "gesis/human-ai-review-deception)"
        )

        external_path = (
            BASE_DIR / "external_comparison.csv"
        )

        if external_path.exists():

            external_metrics = pd.read_csv(

                external_path,

                index_col=0

            )

            st.dataframe(
                external_metrics
            )

            st.bar_chart(
                external_metrics
            )

            st.caption(
                """
                Kết quả trên dữ liệu độc lập giúp
                đánh giá khả năng tổng quát hóa.
                """
            )

        else:

            st.info(
                "Chưa có báo cáo dữ liệu độc lập."
            )


    # ----------------------------------------------
    # TAB 3: CLASSIFICATION REPORT
    # ----------------------------------------------

    with tab3:

        internal_report = (
            BASE_DIR / "classification_report.txt"
        )

        if internal_report.exists():

            st.subheader(
                "Classification Report - Internal"
            )

            st.code(

                internal_report.read_text(
                    encoding="utf-8"
                ),

                language="text"

            )

        external_report = (
            BASE_DIR / "external_classification_report.csv"
        )

        if external_report.exists():

            st.subheader(
                "Classification Report - External"
            )

            report = pd.read_csv(

                external_report,

                index_col=0

            )

            st.dataframe(report)


# ==================================================
# 11. GIỚI THIỆU
# ==================================================

elif page == "Giới thiệu":

    st.title(
        "Giới thiệu đề tài"
    )

    st.markdown(
        """
        ### Tên đề tài

        Xây dựng ứng dụng phát hiện đánh giá
        sản phẩm giả mạo.

        ### Chủ đề

        Chủ đề 4: Học máy trong bảo vệ website
        (Protecting the Consumer Web).

        ### Công nghệ

        - Python
        - Google Colab
        - NLTK
        - TF-IDF
        - Scikit-learn
        - Streamlit

        ### Thuật toán

        - Logistic Regression
        - Multinomial Naive Bayes
        - LinearSVC

        ### Phạm vi

        - OR: Đánh giá gốc.
        - CG: Đánh giá do máy tạo.
        - Phát hiện đánh giá trùng lặp.

        ### Hạn chế

        - Tập trung vào đánh giá tiếng Anh.
        - Chưa xác minh được đánh giá giả do
          con người tự viết.
        - Kết quả dự đoán phụ thuộc vào
          dữ liệu huấn luyện.
        - Trùng lặp không đồng nghĩa với gian lận.
        """
    )


# ==================================================
# 12. FOOTER
# ==================================================

st.divider()

st.caption(
    "Fake Reviews Detection | "
    "Machine Learning & NLP | "
    "Protecting the Consumer Web"
)
