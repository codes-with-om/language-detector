import streamlit as st
import pickle
import time

# -------------------- CONFIG --------------------
st.set_page_config(page_title="Language Detector", page_icon="🌍")

# -------------------- LOAD MODEL --------------------
tfidf = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

# -------------------- FUNCTION --------------------
def predict_language(text):
    text = text.lower().strip()
    vector = tfidf.transform([text])
    prediction = model.predict(vector)
    return prediction[0]

# -------------------- UI --------------------

# Title
st.markdown("<h1 style='text-align: center;'>🌍 Language Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Detect the language of any text instantly</p>", unsafe_allow_html=True)

st.markdown("---")

# Input
user_input = st.text_area("✍️ Enter text:", height=150)

# Button
if st.button("🔍 Detect Language"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text")
    else:
        # Loader animation
        with st.spinner("Detecting language... 🌐"):
            time.sleep(1.5)
            result = predict_language(user_input)

        # Result display (clean)
        st.markdown("---")
        st.markdown(
            f"<h2 style='text-align: center; color:#00C9A7;'>🌐 {result}</h2>",
            unsafe_allow_html=True
        )

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; font-size:14px;'>Built with NLP + Machine Learning With ❤️</p>",
    unsafe_allow_html=True
)