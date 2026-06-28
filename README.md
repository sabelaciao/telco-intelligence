# Telco Intelligence

Segmentación de clientes de telecomunicaciones mediante clustering y generación de recomendaciones personalizadas con IA (Claude).

## Estructura del proyecto

```
telco-intelligence/
├── data/
│   └── raw/          ← CSV de Kaggle (Telco Customer Churn)
├── notebooks/
│   └── 01_eda.ipynb  ← Análisis exploratorio
├── src/
│   ├── clustering.py   ← Preprocesado y K-Means
│   ├── recommender.py  ← Generación de recomendaciones por cluster
│   └── llm.py          ← Integración con Claude (Anthropic)
├── app/
│   └── app.py          ← Interfaz Streamlit
├── requirements.txt
└── README.md
```

## Dataset

Descarga el dataset **Telco Customer Churn** de Kaggle y colócalo en `data/raw/`:
- URL: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Instalación

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Configuración

Crea una variable de entorno con tu API key de Anthropic:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Ejecución

```bash
streamlit run app/app.py
```

## Flujo

1. Sube el CSV en la barra lateral.
2. La app preprocesa los datos, calcula el número óptimo de clusters (silhouette score) y ejecuta K-Means.
3. Selecciona un cluster para ver su perfil y las recomendaciones automáticas.
4. Pulsa "Generar mensaje con IA" para que Claude redacte un mensaje comercial personalizado.
