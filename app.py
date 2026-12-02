
import streamlit as st
import pandas as pd
import joblib
from asistente_ia import generar_explicacion

# Configuracion de la pagina
st.set_page_config(
    page_title="Prediccion de riesgo actuarial",
    page_icon="📊",
    layout="centered"
)

# Cargar modelos
@st.cache_resource
def cargar_modelos():
    preprocesador = joblib.load("preprocesador.pkl")
    kmeans = joblib.load("modelo_kmeans.pkl")
    svm = joblib.load("modelo_svm.pkl")
    mapa_riesgo = joblib.load("mapa_riesgo.pkl")

    return preprocesador, kmeans, svm, mapa_riesgo

preprocesador, kmeans, svm, mapa_riesgo = cargar_modelos()

# Cargar base de datos
df = pd.read_csv("insurance.csv")

# Encabezado
st.title(
    "Predicción de riesgo actuarial - Julio Serrano - "
    "UTH - Computación en la nube"
)

st.caption("K-means + SVM para riesgo actuarial")

# Formulario
with st.form("formulario_riesgo"):

    col1, col2 = st.columns(2)

    with col1:

        edad = st.number_input(
            "Edad",
            min_value=18,
            max_value=100,
            value=35
        )

        bmi = st.number_input(
            "BMI",
            min_value=10.0,
            max_value=70.0,
            value=28.0,
            step=0.1
        )

        fumador = st.selectbox(
            "Fumador",
            ["no", "yes"]
        )

    with col2:

        sexo = st.selectbox(
            "Sexo",
            ["female", "male"]
        )

        hijos = st.number_input(
            "Hijos",
            min_value=0,
            max_value=10,
            value=1
        )

        region = st.selectbox(
            "Región",
            [
                "northeast",
                "northwest",
                "southeast",
                "southwest"
            ]
        )

    cargos = st.number_input(
        "Cargos médicos estimados",
        min_value=0.0,
        value=12000.0,
        step=100.0
    )

    evaluar = st.form_submit_button("Evaluar")

# Procesar los datos
if evaluar:

    datos = pd.DataFrame([{
        "age": edad,
        "sex": sexo,
        "bmi": bmi,
        "children": hijos,
        "smoker": fumador,
        "region": region,
        "charges": cargos
    }])

    datos_procesados = preprocesador.transform(datos)

    # Clasificacion K-means
    cluster_kmeans = int(
        kmeans.predict(datos_procesados)[0]
    )

    # Prediccion SVM
    cluster = int(
        svm.predict(datos_procesados)[0]
    )

    riesgo = mapa_riesgo[cluster]

    st.divider()

    st.header(f"Riesgo actuarial: {riesgo}")

    st.write(f"Cluster asignado: {cluster}")

    if riesgo == "Bajo":
        st.success("Nivel de riesgo bajo")

    elif riesgo == "Medio":
        st.warning("Nivel de riesgo medio")

    else:
        st.error("Nivel de riesgo alto")

    if cluster != cluster_kmeans:
        st.caption(
            f"K-means asignó el cluster {cluster_kmeans}. "
            "Los modelos no coinciden en este perfil."
        )

    # Explicacion mediante Groq
    with st.spinner("Generando análisis con inteligencia artificial..."):

        try:
            explicacion = generar_explicacion(
                riesgo, cluster
            )

            st.info(explicacion)

        except Exception:
            st.warning(
                "No se pudo generar la explicación con Groq."
            )

    st.caption(
        "Clasificación experimental con fines académicos. "
        "No predice probabilidades reales de siniestros."
    )

# Mostrar base de datos
st.divider()

st.subheader("Vista rápida de la base principal")

st.dataframe(
    df.head(10),
    use_container_width=True
)

# Mostrar matriz de confusion
with st.expander("Resultados del entrenamiento SVM"):

    st.image(
        "matriz_confusion.png",
        caption="Matriz de confusión del modelo SVM"
    )

# Informacion academica
st.divider()

st.caption(
    "Universidad Tecnológica de Honduras | "
    "Computación en la nube | Julio Serrano"
)
