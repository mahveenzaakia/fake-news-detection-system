import streamlit as st
import joblib

st.set_page_config(page_title="Fake News Detection")

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("📰 Fake News Detection System")

st.write("Enter a news article and check whether it is Fake or Real.")

news = st.text_area("News Content")

if st.button("Predict"):

    if news.strip() == "":
        st.warning("Please enter news content.")
    else:

        transformed = vectorizer.transform([news])

        prediction = model.predict(transformed)[0]

        if prediction == 1:
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")