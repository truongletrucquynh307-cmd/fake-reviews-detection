import hashlib
import io

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Import module cần thiết để tải Joblib
import features_v3

from functions import (
    CONFIG,
    DEFAULT_THRESHOLD,
    MAX_CSV_ROWS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_DUPLICATE_THRESHOLD,
    find_text_column,
    predict_one,
    predict_batch,
    detect_duplicates,
    evaluate_predictions
)


# ==========================================
# 1. CẤU HÌNH TRANG
# ==========================================

st.set_page_config(
    page_title="Fake Reviews Detection",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


# ==========================================
# 2. TẢI MÔ HÌNH
# ==========================================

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


# ==========================================
# 3. CÁC HÀM HỖ TRỢ GIAO DIỆN
# ==========================================

def download_csv(data, filename):

    csv_bytes = data.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="Tải kết quả CSV",
        data=csv_bytes,
        file_name=filename,
        mime="text/csv",
        key=filename
    )


def show_csv_report(
    filename,
    index_col=None
):

    path = BASE_DIR / filename

    if path.exists():

        report = pd.read_csv(
            path,
            index_col=index_col
        )

        st.dataframe(
            report,
            use_container_width=True
        )

        return report

    st.info(
        f"Chưa có báo cáo {filename}."
    )

    return None


def show_image(filename):

    path = BASE_DIR / filename

    if path.exists():

        st.image(
            str(path),
            use_container_width=True
        )


def read_csv_file(uploaded_file):

    try:

        return pd.read_csv(
            io.BytesIO(
                uploaded_file.getvalue()
            )
        )

    except UnicodeDecodeError:

        return pd.read_csv(
            io.BytesIO(
                uploaded_file.getvalue()
            ),
            encoding="latin-1"
        )


# ==========================================
# 4. THANH ĐIỀU HƯỚNG
# ==========================================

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

st.sidebar.caption(
    "Chủ đề 4: Protecting the Consumer Web"
)

st.sidebar.caption(
    f"Phiên bản: {CONFIG['version']}"
)


# ==========================================
# 5. CÁC CHẾ ĐỘ PHÂN LOẠI
# ==========================================

MODES = {
    "Ưu tiên phát hiện CG (V3.6)": (
        DEFAULT_THRESHOLD
    ),

    "Tiêu chuẩn (V3.4)": 0.0,

    "Hạn chế cảnh báo nhầm (V3.5)": (
        0.4045752528465455
    )
}


def select_mode(key):

    mode = st.selectbox(
        "Chế độ phân tích",
        options=list(MODES.keys()),
        index=0,
        key=key
    )

    threshold = MODES[mode]

    st.caption(
        f"Ngưỡng quyết định: "
        f"{threshold:.4f}"
    )

    return mode, threshold


# ==========================================
# 6. TRANG CHỦ
# ==========================================

if page == "Trang chủ":

    st.title(
        "🛡️ Fake Reviews Detection"
    )

    st.header(
        "Hệ thống phân tích đánh giá sản phẩm"
    )

    st.write(
        """
        Ứng dụng sử dụng học máy và xử lý
        ngôn ngữ tự nhiên để phân biệt đánh giá
        gốc và đánh giá nghi do máy tạo.
        """
    )

    st.caption(
        "Phiên bản V3.6 - Multi-source Training"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nhóm đặc trưng",
        3
    )

    col2.metric(
        "Nhãn phân loại",
        2
    )

    col3.metric(
        "Chế độ phân tích",
        3
    )

    st.divider()

    st.subheader(
        "Các chức năng chính"
    )

    st.markdown(
        """
        - Kiểm tra một đánh giá.
        - Phân loại nhiều đánh giá từ CSV.
        - Phát hiện đánh giá trùng lặp.
        - Đánh giá hiệu suất mô hình.
        - So sánh các phiên bản cải tiến.
        """
    )

    st.divider()

    st.subheader(
        "Kết quả thực nghiệm V3.6"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy Kaggle Test",
        "95.67%"
    )

    col2.metric(
        "Accuracy Hugging Face Test",
        "98.02%"
    )

    col3.metric(
        "Accuracy Amazon + CRSD",
        "60.45%"
    )

    st.caption(
        "Hai tập đầu là kiểm tra cùng nguồn "
        "huấn luyện; Amazon + CRSD là kiểm tra "
        "ngoài nguồn đã được khảo sát."
    )

    st.info(
        "Hệ thống tập trung vào đánh giá "
        "sản phẩm bằng tiếng Anh."
    )


# ==========================================
# 7. KIỂM TRA MỘT ĐÁNH GIÁ
# ==========================================

elif page == "Kiểm tra đánh giá":

    st.title(
        "Kiểm tra đánh giá"
    )

    mode, threshold = select_mode(
        "single_mode"
    )

    review = st.text_area(
        "Nhập nội dung đánh giá tiếng Anh",
        height=180,
        placeholder=(
            "This product works well..."
        )
    )

    if st.button(
        "Phân tích đánh giá",
        type="primary"
    ):

        if not review.strip():

            st.warning(
                "Vui lòng nhập nội dung."
            )

        else:

            result = predict_one(
                review,
                model,
                threshold=threshold
            )

            st.subheader(
                "Kết quả phân tích"
            )

            label = result["label"]

            if label == "CG":

                st.warning(
                    "CG - Nghi do máy tạo"
                )

            elif label == "OR":

                st.success(
                    "OR - Nghi do người viết"
                )

            else:

                st.warning(label)

            col1, col2 = st.columns(2)

            if result["score"] is not None:

                col1.metric(
                    "Decision Score",
                    f"{result['score']:.4f}"
                )

            col2.metric(
                "Decision Threshold",
                f"{threshold:.4f}"
            )

            st.caption(
                "Decision Score là điểm quyết định "
                "của LinearSVC, không phải xác suất."
            )

            st.write(
                "Chế độ:",
                mode
            )


# ==========================================
# 8. PHÂN TÍCH CSV
# ==========================================

elif page == "Phân tích CSV":

    st.title(
        "Phân tích nhiều đánh giá"
    )

    mode, threshold = select_mode(
        "csv_mode"
    )

    st.caption(
        f"Hỗ trợ tối đa "
        f"{MAX_CSV_ROWS:,} đánh giá."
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

        except Exception as error:

            st.error(
                f"Không đọc được CSV: {error}"
            )

            st.stop()

        if data.empty:

            st.warning(
                "File không có dữ liệu."
            )

            st.stop()

        if len(data) > MAX_CSV_ROWS:

            st.error(
                f"File vượt quá "
                f"{MAX_CSV_ROWS:,} dòng."
            )

            st.stop()

        st.metric(
            "Tổng số đánh giá",
            f"{len(data):,}"
        )

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        suggested = find_text_column(
            data
        )

        columns = list(data.columns)

        default_index = (
            columns.index(suggested)
            if suggested in columns
            else 0
        )

        text_column = st.selectbox(
            "Chọn cột nội dung đánh giá",
            columns,
            index=default_index
        )

        # Xác định file và cấu hình hiện tại
        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        signature = (
            file_hash,
            text_column,
            threshold
        )

        if st.button(
            "Bắt đầu phân loại",
            type="primary"
        ):

            progress_bar = st.progress(0)

            status = st.empty()

            def update_progress(
                processed,
                total
            ):

                progress_bar.progress(
                    processed / total
                )

                status.write(
                    f"Đã xử lý "
                    f"{processed:,}/{total:,} "
                    f"đánh giá."
                )

            try:

                with st.spinner(
                    "Đang phân loại..."
                ):

                    result = predict_batch(
                        data,
                        text_column,
                        model,
                        batch_size=(
                            DEFAULT_BATCH_SIZE
                        ),
                        progress_callback=(
                            update_progress
                        ),
                        threshold=threshold
                    )

                st.session_state[
                    "classification_result"
                ] = result

                st.session_state[
                    "classification_signature"
                ] = signature

                progress_bar.progress(1.0)

                status.success(
                    "Hoàn thành phân loại."
                )

            except Exception as error:

                st.error(
                    f"Lỗi phân loại: {error}"
                )

        # Hiển thị kết quả đúng với file
        # và ngưỡng đang được chọn
        if (
            st.session_state.get(
                "classification_signature"
            ) == signature
        ):

            result = st.session_state[
                "classification_result"
            ]

            counts = result[
                "predicted_label"
            ].value_counts()

            or_count = int(
                counts.get("OR", 0)
            )

            cg_count = int(
                counts.get("CG", 0)
            )

            unknown_count = (
                len(result)
                - or_count
                - cg_count
            )

            col1, col2, col3 = (
                st.columns(3)
            )

            col1.metric(
                "OR",
                f"{or_count:,}"
            )

            col2.metric(
                "CG",
                f"{cg_count:,}"
            )

            col3.metric(
                "Không phân loại",
                f"{unknown_count:,}"
            )

            st.bar_chart(counts)

            st.subheader(
                "Kết quả chi tiết"
            )

            st.caption(
                "Hiển thị tối đa 1.000 dòng. "
                "File tải xuống chứa toàn bộ kết quả."
            )

            st.dataframe(
                result.head(1000),
                height=450,
                use_container_width=True
            )

            download_csv(
                result,
                "review_predictions.csv"
            )

            # Nếu file có nhãn thực tế
            st.divider()

            st.subheader(
                "Đánh giá kết quả thực nghiệm"
            )

            label_options = [
                "Không có nhãn thực tế"
            ] + [
                col
                for col in data.columns
                if col not in [
                    text_column,
                    "predicted_label"
                ]
            ]

            default_label_index = (
                label_options.index(
                    "actual_label"
                )
                if "actual_label"
                in label_options
                else 0
            )

            actual_column = st.selectbox(
                "Chọn cột nhãn thực tế",
                label_options,
                index=default_label_index
            )

            if actual_column != (
                "Không có nhãn thực tế"
            ):

                try:

                    metrics = (
                        evaluate_predictions(
                            result,
                            actual_column
                        )
                    )

                    col1, col2, col3, col4 = (
                        st.columns(4)
                    )

                    col1.metric(
                        "Accuracy",
                        f"{metrics['Accuracy']:.2%}"
                    )

                    col2.metric(
                        "Precision CG",
                        f"{metrics['Precision_CG']:.2%}"
                    )

                    col3.metric(
                        "Recall CG",
                        f"{metrics['Recall_CG']:.2%}"
                    )

                    col4.metric(
                        "F1-score CG",
                        f"{metrics['F1_CG']:.2%}"
                    )

                    st.caption(
                        f"Số mẫu được đánh giá: "
                        f"{metrics['Evaluated']:,}/"
                        f"{metrics['Total']:,}"
                    )

                    st.caption(
                        "Nhãn số được quy đổi "
                        "0 = OR, 1 = CG."
                    )

                    st.dataframe(
                        pd.DataFrame(
                            [metrics]
                        ).round(4),
                        use_container_width=True
                    )

                except ValueError as error:

                    st.warning(str(error))


# ==========================================
# 9. PHÁT HIỆN TRÙNG LẶP
# ==========================================

elif page == "Phát hiện trùng lặp":

    st.title(
        "Phát hiện đánh giá trùng lặp"
    )

    st.write(
        "Sử dụng TF-IDF kết hợp "
        "Cosine Similarity."
    )

    st.caption(
        "Hỗ trợ tối đa 2.000 đánh giá."
    )

    threshold = st.slider(
        "Ngưỡng tương đồng",
        min_value=0.50,
        max_value=1.00,
        value=DEFAULT_DUPLICATE_THRESHOLD,
        step=0.01
    )

    uploaded_file = st.file_uploader(
        "Tải file CSV",
        type=["csv"],
        key="duplicate_file"
    )

    if uploaded_file is not None:

        try:

            data = read_csv_file(
                uploaded_file
            )

        except Exception as error:

            st.error(str(error))
            st.stop()

        if data.empty:

            st.warning(
                "File không có dữ liệu."
            )

            st.stop()

        if len(data) > 2000:

            st.error(
                "Chỉ hỗ trợ tối đa "
                "2.000 đánh giá."
            )

            st.stop()

        columns = list(data.columns)

        suggested = find_text_column(
            data
        )

        text_column = st.selectbox(
            "Chọn cột đánh giá",
            columns,
            index=(
                columns.index(suggested)
                if suggested in columns
                else 0
            )
        )

        signature = (
            hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest(),
            text_column,
            threshold
        )

        if st.button(
            "Phát hiện trùng lặp",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Đang tính độ tương đồng..."
                ):

                    result = detect_duplicates(
                        data,
                        text_column,
                        threshold
                    )

                st.session_state[
                    "duplicate_result"
                ] = result

                st.session_state[
                    "duplicate_signature"
                ] = signature

            except Exception as error:

                st.error(str(error))

        if (
            st.session_state.get(
                "duplicate_signature"
            ) == signature
        ):

            result = st.session_state[
                "duplicate_result"
            ]

            st.metric(
                "Số cặp trùng hoặc gần trùng",
                f"{len(result):,}"
            )

            if result.empty:

                st.success(
                    "Không phát hiện cặp "
                    "đánh giá trùng lặp."
                )

            else:

                st.dataframe(
                    result.head(1000),
                    use_container_width=True
                )

                download_csv(
                    result,
                    "duplicate_reviews.csv"
                )


# ==========================================
# 10. ĐÁNH GIÁ MÔ HÌNH
# ==========================================

elif page == "Đánh giá mô hình":

    st.title(
        "Đánh giá mô hình V3.6"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Kiểm tra nội bộ",
        "Kiểm tra ngoài nguồn",
        "So sánh phiên bản",
        "Khảo sát ngưỡng"
    ])

    with tab1:

        st.subheader(
            "So sánh cấu hình trên Validation"
        )

        show_csv_report(
            "model_comparison.csv"
        )

        st.subheader(
            "Kết quả theo nguồn dữ liệu"
        )

        show_csv_report(
            "v3_test_by_source.csv"
        )

        st.subheader(
            "Confusion Matrix"
        )

        show_image(
            "confusion_matrix.png"
        )

        report_path = (
            BASE_DIR
            / "classification_report.txt"
        )

        if report_path.exists():

            st.subheader(
                "Classification Report"
            )

            st.code(
                report_path.read_text(
                    encoding="utf-8"
                ),
                language="text"
            )

    with tab2:

        st.subheader(
            "Amazon + CRSD"
        )

        col1, col2, col3, col4 = (
            st.columns(4)
        )

        col1.metric(
            "Accuracy",
            "60.45%"
        )

        col2.metric(
            "Precision CG",
            "83.82%"
        )

        col3.metric(
            "Recall CG",
            "25.90%"
        )

        col4.metric(
            "F1-score CG",
            "39.57%"
        )

        show_csv_report(
            "external_comparison.csv",
            index_col=0
        )

        show_csv_report(
            "external_classification_report.csv",
            index_col=0
        )

        ranking_path = (
            BASE_DIR
            / "ranking_metrics.csv"
        )

        if ranking_path.exists():

            ranking = pd.read_csv(
                ranking_path
            ).iloc[0]

            col1, col2 = st.columns(2)

            col1.metric(
                "ROC-AUC",
                f"{ranking['ROC_AUC']:.4f}"
            )

            col2.metric(
                "Average Precision",
                f"{ranking['Average_Precision']:.4f}"
            )

        col1, col2 = st.columns(2)

        with col1:

            show_image(
                "roc_curve.png"
            )

        with col2:

            show_image(
                "precision_recall_curve.png"
            )

        st.caption(
            "Tập ngoài nguồn đã được sử dụng "
            "để khảo sát các phiên bản."
        )

    with tab3:

        st.subheader(
            "So sánh V1 đến V3.6"
        )

        comparison = show_csv_report(
            "final_version_comparison.csv",
            index_col=0
        )

        if comparison is not None:

            columns = [
                "Accuracy",
                "Precision_Fake",
                "Recall_Fake",
                "F1_Fake"
            ]

            available = [
                col
                for col in columns
                if col in comparison.columns
            ]

            if available:

                st.line_chart(
                    comparison[available]
                )

        st.caption(
            "Các chỉ số trong bảng so sánh "
            "được biểu diễn theo phần trăm."
        )

    with tab4:

        st.subheader(
            "So sánh ba chế độ phân loại"
        )

        show_csv_report(
            "v36_threshold_comparison.csv",
            index_col=0
        )

        show_csv_report(
            "v34_v36_internal_comparison.csv"
        )

        show_image(
            "threshold_experiment.png"
        )


# ==========================================
# 11. GIỚI THIỆU
# ==========================================

elif page == "Giới thiệu":

    st.title(
        "Giới thiệu hệ thống"
    )

    st.markdown(
        """
        ### Chủ đề 4: Protecting the Consumer Web

        **Đề tài:** Xây dựng ứng dụng phát hiện
        đánh giá sản phẩm giả mạo.

        ### Công nghệ sử dụng

        - Python.
        - Scikit-learn.
        - Google Colab.
        - Streamlit.
        - GitHub.

        ### Dữ liệu huấn luyện

        - Fake Reviews Dataset (Kaggle).
        - Human-AI Review Deception.

        ### Mô hình phân loại

        - Light Preprocessing.
        - Word TF-IDF.
        - Character TF-IDF.
        - 15 Stylometric Features.
        - FeatureUnion.
        - LinearSVC Balanced.

        ### Ngưỡng quyết định

        - V3.6: -0,1.
        - V3.4: 0.
        - V3.5: 0,404575.

        ### Phát hiện trùng lặp

        TF-IDF kết hợp Cosine Similarity,
        ngưỡng mặc định 0,85.

        ### Phạm vi và hạn chế

        - Tập trung vào đánh giá tiếng Anh.
        - Phân loại theo nguồn gốc người/máy.
        - Chưa xác minh được đánh giá giả
          do người thật viết.
        - Khả năng tổng quát hóa trên
          dữ liệu mới còn hạn chế.
        - Đánh giá trùng lặp không đồng nghĩa
          với đánh giá gian lận.
        """
    )

    st.markdown(
        """
        ### Nguồn dữ liệu

        - [Fake Reviews Dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)
        - [Human-AI Review Deception](https://huggingface.co/datasets/gesis/human-ai-review-deception)
        - [Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
        - [CRSD](https://huggingface.co/datasets/InfinitodeLTD/CRSD)
        """
    )