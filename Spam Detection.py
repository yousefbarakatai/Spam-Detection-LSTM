import streamlit as st
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="AI Spam Detection System",
    layout="centered",
    page_icon="📩"
)

st.image("spam.jpg")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("📩 Spam Detector Pro")

    st.write("""
    Enter a message and the model will predict
    whether it is **Spam or Ham (Not Spam)**.

    This system is powered by a Deep Learning model.
    """)

    st.subheader("🧠 Model Info")
    st.write("• Task: Spam Detection")
    st.write("• Model: Bidirectional LSTM")
    st.write("• Text Processing: Cleaning + Tokenization + Padding")
    st.write("• Framework: TensorFlow / Keras")

    st.subheader("👨‍💻 About the Developer")
    st.markdown("Developed by: Eng. [Yousef Barakat](https://www.linkedin.com/in/yousef-ahmed-95868b276/)")
    st.write("📧 ya139471@gmail.com")
    st.write("📞 01032037435")

# ---------------- Load Model ----------------
model = load_model("model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ---------------- Title ----------------
st.title("🚀 AI Spam Detection System")

st.write("Enter a message to check if it's Spam or Not.")

# ---------------- Input ----------------
message = st.text_area("✍️ Write your message here:")

predict_btn = st.button("🔍 Detect")

# ---------------- Text Cleaning ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    return text

# ---------------- Prediction ----------------
max_length = 100  # ✅ نفس اللي في التدريب

if predict_btn:

    if message.strip() == "":
        st.warning("⚠️ Please enter a message first.")

    elif len(message.split()) < 2:
        st.warning("⚠️ Please enter a more meaningful message.")

    else:
        clean_msg = clean_text(message)

        sequence = tokenizer.texts_to_sequences([clean_msg])
        padded = pad_sequences(sequence, maxlen=max_length, padding='post')

        prediction = model.predict(padded)[0][0]

        st.markdown("---")

        if prediction > 0.6:
            st.error(f"🚨 Spam Message ({prediction:.2f})")
        else:
            st.success(f"✅ Not Spam (Ham) ({1 - prediction:.2f})")
            st.balloons()