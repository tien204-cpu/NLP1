import torch
import streamlit as st

from translate import load_model, translate_sentence


@st.cache_resource
def load_translation_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, trg_vocab = load_model(device)
    return model, src_vocab, trg_vocab, device


def main():
    st.set_page_config(page_title="Anh → Pháp LSTM", page_icon="🌐")
    st.title("Dịch máy Anh → Pháp với Encoder-Decoder LSTM")
    st.write("Mô hình Encoder-Decoder LSTM với Attention, huấn luyện trên Multi30k.")

    model, src_vocab, trg_vocab, device = load_translation_model()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tiếng Anh")
        src_text = st.text_area("Nhập câu tiếng Anh", height=150, key="src")
        translate_btn = st.button("Dịch", type="primary")
    with col2:
        st.subheader("Tiếng Pháp")
        output_placeholder = st.empty()

    if translate_btn:
        if not src_text.strip():
            output_placeholder.warning("Vui lòng nhập câu tiếng Anh.")
        else:
            result = translate_sentence(src_text, model, src_vocab, trg_vocab, device)
            translation = result.translation
            if translation.strip() == "":
                output_placeholder.info("Không tạo được bản dịch (câu rỗng).")
            else:
                output_placeholder.success(translation)
            if result.unknown_tokens:
                st.caption(
                    "Các từ ngoài từ vựng: " + ", ".join(result.unknown_tokens)
                )

    st.markdown("---")
    st.markdown("**Gợi ý:** Thử các câu đơn giản như 'A man is riding a bike.' hoặc 'Two children are playing in the park.' để xem kết quả.")


if __name__ == "__main__":
    main()
