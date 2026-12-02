
import os
from groq import Groq
from dotenv import load_dotenv

# Cargar la clave API
load_dotenv()

def generar_explicacion(riesgo, cluster):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("No se encontro la clave API de Groq.")

    cliente = Groq(api_key=api_key)

    prompt = f"""
    Actua como un asistente educativo de analisis actuarial.

    El modelo de aprendizaje automatico obtuvo:

    Nivel de riesgo: {riesgo}
    Cluster asignado: {cluster}

    Genera una respuesta en español que incluya:

    1. Una breve explicacion del resultado.
    2. Tres recomendaciones prudentes.
    3. Una conclusion breve.

    Utiliza un lenguaje profesional y facil de entender.
    Aclara que es una clasificacion experimental academica.
    No inventes probabilidades de siniestros ni diagnosticos.
    No recomiendes cambios especificos de primas o cobertura.
    Utiliza formato Markdown.
    Los niveles de riesgo se asignan según los cargos médicos
    promedio de cada cluster.
    No afirmes que el modelo calcula frecuencia, severidad
    o probabilidades de siniestros futuros.
    Limita la explicación a los resultados del agrupamiento.
    """

    respuesta = cliente.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.5,
        max_completion_tokens=2048
    )

    return respuesta.choices[0].message.content


# Prueba de funcionamiento
if __name__ == "__main__":

    resultado = generar_explicacion("Bajo", 1)

    print("\nRespuesta de la inteligencia artificial:\n")
    print(resultado)
