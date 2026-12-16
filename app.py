import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Iris Sınıflandırma", page_icon="🌸")

@st.cache_resource
def model_egit():
    iris = load_iris()

    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, iris.target_names, accuracy

model, siniflar, accuracy = model_egit()

st.title("🌸 Iris Çiçeği Sınıflandırma")
st.write("Çiçeğin ölçülerini girerek türünü tahmin edebilirsiniz.")

st.metric("Model Doğruluğu", f"%{accuracy * 100:.2f}")

st.divider()

with st.form("tahmin_formu"):
    a = st.number_input("Çanak yaprak uzunluğu (cm)", value=None)
    b = st.number_input("Çanak yaprak genişliği (cm)", value=None)
    c = st.number_input("Taç yaprak uzunluğu (cm)", value=None)
    d = st.number_input("Taç yaprak genişliği (cm)", value=None)

    buton = st.form_submit_button("Tahmin Et")

if buton:
    girdiler = [a, b, c, d]

    if any(x is None for x in girdiler):
        st.error("Lütfen tüm alanları doldurunuz.")

    elif any(x <= 0 or x > 10 for x in girdiler):
        st.error("Ölçüler 0 ile 10 cm arasında olmalıdır.")

    else:
        tahmin = model.predict([girdiler])[0]
        olasiliklar = model.predict_proba([girdiler])[0]

        st.success(f"Tahmin edilen tür: {siniflar[tahmin].capitalize()}")

        st.subheader("Tahmin Olasılıkları")

        for isim, olasilik in zip(siniflar, olasiliklar):
            st.write(f"{isim.capitalize()}: %{olasilik * 100:.2f}")
            st.progress(float(olasilik))