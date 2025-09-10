# app.py
import streamlit as st
import pandas as pd
from openpyxl import load_workbook
import datetime
import joblib
import numpy as np
import nltk
import dossier_utils as utils

# --- Configuración de la página ---
# --- CAMBIO FENAVI: Título, ícono y branding actualizados ---
st.set_page_config(
    page_title="Monitor de Medios | Fenavi",
    page_icon="🐔", # Ícono de pollo o huevo 🥚
    layout="wide"
)

# --- Descarga NLTK stopwords si es necesario ---
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    with st.spinner("Descargando recursos de lenguaje por primera vez..."):
        nltk.download('stopwords')
    st.success("Recursos de lenguaje listos.")

# ==============================================================================
# FUNCIONES DE CARGA Y PROCESO PRINCIPAL
# ==============================================================================

@st.cache_resource
def load_ml_models():
    """Carga los pipelines completos de sentimiento y tema."""
    try:
        sentiment_pipeline = joblib.load('pipeline_sentimiento.pkl')
        topic_pipeline = joblib.load('pipeline_tema.pkl')
        return sentiment_pipeline, topic_pipeline
    except FileNotFoundError as e:
        st.error(f"Error Crítico: No se encontró el archivo de modelo: {e.filename}. Asegúrate de que 'pipeline_sentimiento.pkl' y 'pipeline_tema.pkl' estén en la misma carpeta.")
        st.stop()

def read_and_expand_dossier(dossier_file):
    # ... (Esta función no necesita cambios) ...
    wb = load_workbook(dossier_file)
    sheet = wb.active
    original_headers = [cell.value for cell in sheet[1] if cell.value]
    rows_data = []
    for row in sheet.iter_rows(min_row=2, values_only=False):
        if all(c.value is None for c in row): continue
        row_values = {}
        for i, header in enumerate(original_headers):
            if header in ['Link Nota', 'Link (Streaming - Imagen)']:
                row_values[header] = utils.extract_link_from_cell(row[i])
            else:
                row_values[header] = row[i].value
        menciones_str = str(row_values.get('Menciones - Empresa') or '')
        menciones = [m.strip() for m in menciones_str.split(';') if m.strip()]
        if not menciones:
            rows_data.append(row_values)
        else:
            for mencion in menciones:
                new_row = row_values.copy()
                new_row['Menciones - Empresa'] = mencion
                rows_data.append(new_row)
    return pd.DataFrame(rows_data)

def run_full_process(dossier_file, config_file):
    st.markdown("---")
    progress_bar = st.progress(0, text="Iniciando proceso...")

    # --- La lógica de procesamiento de los pasos 1 al 8 se mantiene idéntica ---
    # --- El código es agnóstico al cliente, solo cambian los datos de entrada ---
    
    # 1. Carga de modelos y configuración
    progress_bar.progress(5, text="Paso 1/8: Cargando modelos y configuración...")
    sentiment_pipeline, topic_pipeline = load_ml_models()
    try:
        config_sheets = pd.read_excel(config_file, sheet_name=None)
        region_map = pd.Series(config_sheets['Regiones'].iloc[:, 1].values, index=config_sheets['Regiones'].iloc[:, 0].astype(str).str.lower().str.strip()).to_dict()
        internet_map = pd.Series(config_sheets['Internet'].iloc[:, 1].values, index=config_sheets['Internet'].iloc[:, 0].astype(str).str.lower().str.strip()).to_dict()
    except Exception as e:
        st.error(f"Error al cargar `Configuracion.xlsx`: {e}. Revisa que contenga las pestañas 'Regiones' e 'Internet'.")
        st.stop()

    # 2. Lectura y Expansión del Dossier
    progress_bar.progress(15, text="Paso 2/8: Leyendo dossier de medios...")
    df = read_and_expand_dossier(dossier_file)

    # 3. Limpieza y Normalización
    progress_bar.progress(25, text="Paso 3/8: Normalizando y enriqueciendo datos...")
    if 'Fecha' in df.columns:
        df['Fecha'] = pd.to_datetime(df['Fecha'], errors='coerce', dayfirst=True)
    df['Título Limpio'] = df['Título'].apply(utils.clean_title_for_output)
    df['Resumen - Aclaracion'] = df['Resumen - Aclaracion'].apply(utils.corregir_resumen)
    tipo_medio_map = {'online': 'Internet', 'diario': 'Prensa', 'am': 'Radio', 'fm': 'Radio', 'aire': 'Televisión', 'cable': 'Televisión', 'revista': 'Revista'}
    df['Tipo de Medio'] = df['Tipo de Medio'].str.lower().str.strip().map(tipo_medio_map).fillna(df['Tipo de Medio'])
    df['Región'] = df['Medio'].astype(str).str.lower().str.strip().map(region_map)
    is_internet = df['Tipo de Medio'] == 'Internet'
    df.loc[is_internet, 'Medio'] = df.loc[is_internet, 'Medio'].astype(str).str.lower().str.strip().map(internet_map).fillna(df.loc[is_internet, 'Medio'])

    # 4. Reorganización de Columnas
    progress_bar.progress(40, text="Paso 4/8: Reorganizando columnas...")
    # ... (sin cambios aquí) ...

    # 5. Detección de Duplicados
    progress_bar.progress(50, text="Paso 5/8: Identificando noticias duplicadas...")
    df = utils.detect_duplicates_optimized(df)

    # 6. Aplicación de Modelos de IA
    progress_bar.progress(70, text="Paso 6/8: Analizando Tono y Tema con modelos locales...")
    df_valid = df[~df['is_duplicate']].copy()
    if not df_valid.empty:
        df_valid['texto_para_ia'] = df_valid['Título Limpio'].fillna('') + ' ' + df_valid['Resumen - Aclaracion'].fillna('')
        preds_sent = sentiment_pipeline.predict(df_valid['texto_para_ia'])
        label_map_inv = {1: 'Positivo', 0: 'Neutro', -1: 'Negativo'}
        df_valid['Tono'] = [label_map_inv.get(p, 'Indefinido') for p in preds_sent]
        df_valid["resumen_procesado"] = df_valid["texto_para_ia"].apply(utils.preprocess_text_for_topic)
        df_valid["Temas Generales - Tema"] = topic_pipeline.predict(df_valid["resumen_procesado"])
        df.update(df_valid[['Tono', 'Temas Generales - Tema']])

    # 7. Homogeneización y Asignación de Temas
    progress_bar.progress(85, text="Paso 7/8: Consolidando temas...")
    df_valid_homog = df[~df['is_duplicate']].copy()
    if not df_valid_homog.empty and 'Temas Generales - Tema' in df_valid_homog.columns:
        df_valid_homog['titulo_norm_homog'] = df_valid_homog['Título'].apply(utils.normalize_title_for_comparison)
        homogenized_temas = df_valid_homog.groupby('titulo_norm_homog')['Temas Generales - Tema'].transform(lambda x: x.mode()[0] if not x.mode().empty else x)
        df_valid_homog['Temas Generales - Tema'] = homogenized_temas
        df.update(df_valid_homog[['Temas Generales - Tema']])
    if 'Temas Generales - Tema' in df.columns:
        df['Tema'] = df['Temas Generales - Tema'].fillna('Indefinido')
    df.loc[df['is_duplicate'], ['Tono', 'Tema', 'Temas Generales - Tema']] = 'Duplicada'
    df['Título'] = df['Título Limpio']

    # 8. Generación de Resultados
    progress_bar.progress(100, text="Paso 8/8: ¡Análisis completado!")
    st.balloons()
    final_order = ["ID Noticia", "Fecha", "Hora", "Medio", "Tipo de Medio", "Sección - Programa", "Región", "Título", "Tono", "Tema", "Temas Generales - Tema", "Resumen - Aclaracion", "Link Nota", "Link (Streaming - Imagen)", "Menciones - Empresa"]
    
    st.subheader("📊 Resumen del Análisis")
    col1, col2, col3 = st.columns(3)
    col1.metric("Noticias Totales Procesadas", len(df))
    dups_count = df['is_duplicate'].sum()
    col2.metric("Noticias Marcadas como Duplicadas", dups_count)
    col3.metric("Noticias Únicas Analizadas con IA", len(df) - dups_count)

    # --- CAMBIO FENAVI: Nombre del archivo de salida ---
    excel_data = utils.to_excel_from_df(df, final_order)
    st.download_button(label="📥 Descargar Reporte Procesado", data=excel_data, file_name=f"Reporte_Prensa_Fenavi_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}.xlsx", mime="application/vnd.openxmlformats-officedocument.sheet")

    st.subheader("✍️ Previsualización de Resultados")
    final_cols_in_df = [col for col in final_order if col in df.columns]
    df_display = df[final_cols_in_df].copy()
    if 'Fecha' in df_display.columns:
        df_display['Fecha'] = pd.to_datetime(df_display['Fecha']).dt.strftime('%d/%m/%Y').replace('NaT', 'FECHA INVÁLIDA')
    st.dataframe(df_display, use_container_width=True, hide_index=True)

# ==============================================================================
# INTERFAZ PRINCIPAL DE STREAMLIT
# ==============================================================================
# --- CAMBIO FENAVI: Títulos y descripciones ---
st.title("🐔 Monitor de Medios para el Sector Avícola")
st.markdown("##### Herramienta de IA para el análisis de Tono y Tema en menciones de **Fenavi** y el sector.")
st.info("**Instrucciones de uso:**\n\n1. Carga tu dossier de noticias y el archivo `Configuracion.xlsx`.\n2. Haz clic en '▶️ Iniciar Análisis Completo' para procesar la información.")

with st.expander("Ver estructura requerida para Configuracion.xlsx"):
    st.markdown("""
    - **Regiones**: Columna A (Medio), Columna B (Región).
    - **Internet**: Columna A (Medio Original), Columna B (Medio Mapeado).
    """)

uploaded_files = st.file_uploader("Cargue aquí su Dossier de noticias y el archivo de Configuración", type=["xlsx"], accept_multiple_files=True)

dossier_file, config_file = None, None
if uploaded_files:
    for file in uploaded_files:
        if 'config' in file.name.lower():
            config_file = file
        else:
            dossier_file = file

if dossier_file: st.success(f"✅ Archivo Dossier cargado: **{dossier_file.name}**")
else: st.warning("⚠️ Falta cargar el archivo Dossier.")

if config_file: st.success(f"✅ Archivo de Configuración cargado: **{config_file.name}**")
else: st.warning("⚠️ Falta cargar el archivo `Configuracion.xlsx`.")

if st.button("▶️ Iniciar Análisis Completo", disabled=not (dossier_file and config_file), type="primary"):
    run_full_process(dossier_file, config_file)
