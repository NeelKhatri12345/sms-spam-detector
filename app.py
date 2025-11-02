import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load('spam_model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Streamlit page setup
st.set_page_config(page_title="SMS Spam Detector", page_icon="📱", layout="centered")

st.title("📱 SMS Spam Detection App")
st.write("This app detects whether an SMS is **Spam** or **Not Spam** using a trained Naive Bayes model.")

# User input
message = st.text_area("✉️ Enter your SMS message below:", height=150)

# Predict button
if st.button("🔍 Predict"):
    if message.strip() == "":
        st.warning("Please enter a message first!")
    else:
        input_data = vectorizer.transform([message])
        prediction = model.predict(input_data)[0]

        if prediction == 1:
            st.error("🚨 This message is **SPAM**.")
        else:
            st.success("✅ This message is **NOT SPAM**.")
