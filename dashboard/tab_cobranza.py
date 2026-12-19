# ============================================================
# TAB 6 — AGENTE DE COBRANZA
# ============================================================
# Interfaz del Agente de Cobranza para Credit Risk Scoring.
# Incluye EWS, RAG + Claude, chat y Agente Level 3 con
# aprobación/cancelación persistente de acciones críticas.
# ============================================================

import json
import os
import sys
import warnings
from pathlib import Path

import anthropic
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

warnings.filterwarnings("ignore")

# ── Agente de Cobranza Level 3 — importación opcional ───────────────────────
_LEVEL3_OK = False
try:
    _crm_path = str(Path(__file__).parent.parent / "src")
    if _crm_path not in sys.path:
        sys.path.insert(0, _crm_path)

    from crm import (
        inicializar_crm as _inicializar_crm,
        ejecutar_agente as _ejecutar_agente,
        ejecutar_lote_ews as _ejecutar_lote_ews,
        aprobar_accion_pendiente as _aprobar_accion_pendiente,
        cancelar_accion_pendiente as _cancelar_accion_pendiente,
        listar_acciones_pendientes as _listar_acciones_pendientes,
        get_db_path as _get_db_path,
    )
    _LEVEL3_OK = True
except ImportError:
    pass

# ── Rutas y configuración ──────────────────────────────────────────────────
DASHBOARD_PATH = Path(__file__).parent
BASE_PATH = DASHBOARD_PATH.parent
MODELS_PATH = DASHBOARD_PATH / "models"
COLLECTIONS_PATH = BASE_PATH / "src" / "collections"

if str(BASE_PATH / "src") not in sys.path:
    sys.path.insert(0, str(BASE_PATH / "src"))

UMBRAL_EWS = 0.20
UMBRAL_MORA_DIAS = 5


# ── Carga de recursos ──────────────────────────────────────────────────────
@st.cache_resource
def cargar_modelo_ews():
    ruta = MODELS_PATH / "modelo_ews.pkl"
    return joblib.load(ruta) if ruta.exists() else None


@st.cache_resource
def cargar_shap_ews():
    ruta = MODELS_PATH / "shap_ews_explainer.pkl"
    return joblib.load(ruta) if ruta.exists() else None


@st.cache_resource
def cargar_metadata_ews():
    ruta = MODELS_PATH / "ews_metadata.pkl"
    return joblib.load(ruta) if ruta.exists() else None


@st.cache_resource
def cargar_rag():
    """Carga ChromaDB y embeddings; reindexa si la colección está vacía."""
    try:
        os.environ.pop("SSL_CERT_FILE", None)
        os.environ.pop("SSL_CERT_DIR", None)

        import chromadb
        import openpyxl
        from docx import Document as DocxDocument
        from sentence_transformers import SentenceTransformer

        config_path = MODELS_PATH / "chroma_config.pkl"
        if not config_path.exists():
            st.error("chroma_config.pkl no encontrado")
            return None, None, None

        config = joblib.load(config_path)
        chroma_client = chromadb.PersistentClient(path=config["chroma_path"])
        collection_name = config["collection_name"]
        modelo_emb = SentenceTransformer(config["modelo_embeddings"])

        colecciones = [c.name for c in chroma_client.list_collections()]
        necesita_indexar = (
            collection_name not in colecciones
            or chroma_client.get_collection(collection_name).count() == 0
        )

        if necesita_indexar:
            st.info("⚙️ Inicializando base de conocimiento RAG...")
            if collection_name in colecciones:
                chroma_client.delete_collection(collection_name)

            coleccion = chroma_client.create_collection(
                name=collection_name, metadata={"version": "1.0"}
            )
            docs_path = COLLECTIONS_PATH / "documentos"
            if not docs_path.exists():
                st.error(f"Carpeta de documentos no encontrada: {docs_path}")
                return None, None, None

            chunks_total = []
            extensiones = {".docx", ".xlsx", ".txt"}

            for archivo in sorted(os.listdir(docs_path)):
                ext = Path(archivo).suffix.lower()
                if ext not in extensiones:
                    continue

                ruta_archivo = docs_path / archivo
                try:
                    if ext == ".docx":
                        doc = DocxDocument(str(ruta_archivo))
                        texto = "\n".join(
                            p.text.strip() for p in doc.paragraphs if p.text.strip()
                        )
                    elif ext == ".xlsx":
                        wb = openpyxl.load_workbook(str(ruta_archivo))
                        lineas = []
                        for hoja in wb.sheetnames:
                            ws = wb[hoja]
                            headers = []
                            for i, fila in enumerate(ws.iter_rows(values_only=True)):
                                if i == 0:
                                    headers = [str(h) for h in fila if h]
                                    continue
                                if any(c for c in fila):
                                    partes = [
                                        f"{headers[j]}: {v}"
                                        for j, v in enumerate(fila)
                                        if v and j < len(headers)
                                    ]
                                    if partes:
                                        lineas.append(" | ".join(partes))
                        texto = "\n".join(lineas)
                    else:
                        with open(
                            ruta_archivo, "r", encoding="utf-8", errors="ignore"
                        ) as f:
                            texto = f.read()

                    chunk_size, overlap = 800, 100
                    inicio = 0
                    while inicio < len(texto):
                        fin = inicio + chunk_size
                        if fin < len(texto):
                            ultimo = max(
                                texto.rfind(".", inicio, fin),
                                texto.rfind("\n", inicio, fin),
                            )
                            if ultimo > inicio:
                                fin = ultimo + 1
                        chunk = texto[inicio:fin].strip()
                        if chunk:
                            chunks_total.append({
                                "id": f"{archivo}__chunk_{len(chunks_total):03d}",
                                "texto": chunk,
                                "archivo": archivo,
                            })
                        inicio = max(inicio + 1, fin - overlap)
                except Exception as e:
                    st.warning(f"Error procesando {archivo}: {e}")

            batch_size = 10
            for i in range(0, len(chunks_total), batch_size):
                lote = chunks_total[i:i + batch_size]
                textos = [c["texto"] for c in lote]
                embeddings = modelo_emb.encode(
                    textos, show_progress_bar=False
                ).tolist()
                coleccion.add(
                    ids=[c["id"] for c in lote],
                    documents=textos,
                    embeddings=embeddings,
                    metadatas=[{"archivo": c["archivo"]} for c in lote],
                )

            st.success(
                f"✅ Base de conocimiento inicializada: "
                f"{len(chunks_total)} fragmentos indexados"
            )
        else:
            coleccion = chroma_client.get_collection(collection_name)

        return coleccion, modelo_emb, config

    except Exception as e:
        st.error(f"Error cargando RAG: {e}")
        return None, None, None


def obtener_api_key():
    """Lee la API key de Anthropic desde secrets, entorno o .env."""
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        return api_key

    env_path = BASE_PATH / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for linea in f:
                if linea.startswith("ANTHROPIC_API_KEY"):
                    return linea.split("=", 1)[1].strip().strip('"').strip("'")
    return None


@st.cache_data
def generar_clientes_riesgo(n_clientes: int = 200):
    """Genera una muestra simulada de clientes para la demostración EWS."""
    np.random.seed(42)
    clientes = []

    for i in range(n_clientes):
        prob = np.random.beta(2, 3) * 0.8 + 0.20
        dias_base = int(prob * 100)
        dias = max(0, int(np.random.normal(dias_base, 15)))
        carga = np.random.uniform(0.25, 0.85)
        recurrente = np.random.choice([0, 1], p=[0.3, 0.7])
        cuotas = np.random.randint(3, 36)
        dpd = max(0, int(np.random.normal(dias * 0.8, 5)))

        clientes.append({
            "cliente_id": f"CLI-{100000 + i:06d}",
            "probabilidad_mora": round(prob, 3),
            "max_dias_atraso": dias,
            "max_dpd": dpd,
            "carga_financiera": round(carga, 2),
            "es_cliente_recurrente": recurrente,
            "n_cuotas_total": cuotas,
            "monto_credito": np.random.randint(50000, 800000),
        })

    df = pd.DataFrame(clientes)
    df = df[df["probabilidad_mora"] >= UMBRAL_EWS].copy()
    return df.sort_values(
        "probabilidad_mora", ascending=False
    ).reset_index(drop=True)


def clasificar_nivel_mora(dias: int) -> tuple:
    """Retorna nivel, color y emoji según los días de atraso."""
    if dias == 0:
        return "Preventiva", "#FFA500", "🟡"
    if dias <= 7:
        return "Alerta temprana", "#FF8C00", "🟠"
    if dias <= 30:
        return "Mora leve", "#FF4500", "🔴"
    if dias <= 90:
        return "Mora media", "#DC143C", "🔴"
    return "Mora grave", "#8B0000", "🆘"


def consultar_rag_dashboard(
    cliente_info: dict, coleccion, modelo_emb, n_resultados: int = 3
) -> dict:
    """Recupera documentos prioritarios y complementarios desde ChromaDB."""
    dias = cliente_info.get("max_dias_atraso", 0)

    if dias == 0:
        nivel = "preventiva sin atraso alerta temprana"
    elif dias <= 7:
        nivel = "preventiva 1 a 7 días atraso"
    elif dias <= 30:
        nivel = "temprana 8 a 30 días atraso"
    elif dias <= 90:
        nivel = "media 31 a 90 días reestructura"
    else:
        nivel = "tardía más de 90 días quita"

    recurrente = cliente_info.get("es_cliente_recurrente", 0)
    carga = cliente_info.get("carga_financiera", 0)
    perfil = "cliente recurrente" if recurrente else "cliente nuevo"
    if carga > 0.5:
        perfil += " carga financiera alta"

    query = f"estrategia cobranza {nivel} {perfil} acciones protocolo contacto"

    if dias <= 7:
        archivo_prio = "01_estrategia_preventiva.docx"
    elif dias <= 30:
        archivo_prio = "02_estrategia_temprana.docx"
    elif dias <= 90:
        archivo_prio = "03_estrategia_media.docx"
    else:
        archivo_prio = "04_estrategia_tardia.docx"

    embedding_q = modelo_emb.encode([query]).tolist()
    res_prio = coleccion.query(
        query_embeddings=embedding_q, n_results=1,
        where={"archivo": archivo_prio},
    )
    res_comp = coleccion.query(
        query_embeddings=embedding_q, n_results=n_resultados,
        where={"archivo": {"$ne": archivo_prio}},
    )

    docs = []
    if res_prio["documents"][0]:
        docs.append({
            "archivo": res_prio["metadatas"][0][0]["archivo"],
            "contenido": res_prio["documents"][0][0],
            "tipo": "prioritario",
        })

    archivos_vistos = {d["archivo"] for d in docs}
    for doc, meta in zip(res_comp["documents"][0], res_comp["metadatas"][0]):
        if meta["archivo"] not in archivos_vistos:
            docs.append({
                "archivo": meta["archivo"],
                "contenido": doc,
                "tipo": "complementario",
            })
            archivos_vistos.add(meta["archivo"])

    partes = []
    for doc in docs:
        nombre = (
            doc["archivo"].replace(".docx", "").replace(".xlsx", "")
            .replace("_", " ").title()
        )
        tipo = "📌 PRIORITARIO" if doc["tipo"] == "prioritario" else "📄 Complementario"
        partes.append(f"[{tipo} — {nombre}]\n{doc['contenido']}")

    return {
        "contexto_rag": "\n\n".join(partes),
        "docs_usados": [d["archivo"] for d in docs],
    }


def generar_estrategia(
    cliente_info: dict, coleccion, modelo_emb, historial_chat: list = None
) -> str:
    """Genera estrategia de cobranza con RAG + Claude API."""
    api_key = obtener_api_key()
    if not api_key:
        return "❌ API key de Anthropic no configurada."

    resultado_rag = consultar_rag_dashboard(cliente_info, coleccion, modelo_emb)
    dias = cliente_info.get("max_dias_atraso", 0)
    prob = cliente_info.get("probabilidad_mora", 0)
    carga = cliente_info.get("carga_financiera", 0)
    recurrente = cliente_info.get("es_cliente_recurrente", 0)
    nivel, _, _ = clasificar_nivel_mora(dias)

    perfil_texto = f"""
CLIENTE EN RIESGO:
  ID                  : {cliente_info.get('cliente_id', 'N/A')}
  Probabilidad mora   : {prob:.1%}
  Días de atraso      : {dias} días ({nivel})
  Carga financiera    : {carga:.1%} del ingreso
  Cliente recurrente  : {'Sí' if recurrente else 'No'}
  Total cuotas        : {cliente_info.get('n_cuotas_total', 0)}
  Monto crédito       : ${cliente_info.get('monto_credito', 0):,}
""".strip()

    prompt_sistema = """Eres el Agente de Cobranza del sistema de
inteligencia crediticia. Generas estrategias personalizadas y accionables.

REGLAS:
- Basa tu respuesta únicamente en los documentos proporcionados.
- Sé específico: el gestor debe saber qué hacer HOY.
- Respeta siempre el marco legal CONDUSEF.
- Máximo 250 palabras por respuesta.
- Si preguntan algo fuera del contexto de cobranza, redirige amablemente."""

    messages = list(historial_chat) if historial_chat else [{
        "role": "user",
        "content": f"""
{perfil_texto}

DOCUMENTOS DE REFERENCIA:
{'=' * 50}
{resultado_rag['contexto_rag']}
{'=' * 50}

Genera la estrategia de cobranza para este cliente:
1. Acción inmediata (HOY)
2. Guión para la llamada (2-3 líneas)
3. Oferta a presentar
4. Escalamiento si no hay respuesta en 48h
5. Restricciones CONDUSEF relevantes
""",
    }]

    try:
        cliente_anthropic = anthropic.Anthropic(api_key=api_key)
        respuesta = cliente_anthropic.messages.create(
            model="claude-sonnet-5-5",
            max_tokens=800,
            system=prompt_sistema,
            messages=messages,
        )
        bloques = [
            bloque.text for bloque in respuesta.content
            if getattr(bloque, "type", None) == "text"
        ]
        texto = "\n".join(bloques).strip()
        if not texto:
            raise ValueError("Claude no devolvió contenido de texto.")
        return texto
    except Exception as e:
        return f"❌ Error al generar estrategia: {e}"


# ── Funciones auxiliares — Agente Level 3 ───────────────────────────────────
@st.cache_data(ttl=10)
def _crm_clientes():
    if not _LEVEL3_OK:
        return pd.DataFrame()
    import sqlite3
    with sqlite3.connect(str(_get_db_path())) as con:
        df = pd.read_sql(
            """SELECT cliente_id, nombre, etapa_cobranza,
               ROUND(ews_score,3) AS ews_score, dias_mora,
               ROUND(monto_adeudado,2) AS monto_adeudado,
               gestionado_humano
               FROM clientes ORDER BY ews_score DESC""",
            con,
        )
    df["gestionado_humano"] = df["gestionado_humano"].apply(
        lambda x: "🔒 Bloqueado" if x else "✅ Activo"
    )
    return df


@st.cache_data(ttl=10)
def _crm_escalaciones_pendientes():
    if not _LEVEL3_OK:
        return pd.DataFrame()
    import sqlite3
    with sqlite3.connect(str(_get_db_path())) as con:
        return pd.read_sql(
            """SELECT e.escalacion_id, e.cliente_id, c.nombre,
               e.nivel, SUBSTR(e.motivo,1,70) AS motivo, e.timestamp
               FROM escalaciones e
               JOIN clientes c ON e.cliente_id = c.cliente_id
               WHERE e.estado = 'pendiente'
               ORDER BY e.timestamp DESC""",
            con,
        )


@st.cache_data(ttl=10)
def _crm_log_decisiones(limite: int = 20):
    if not _LEVEL3_OK:
        return pd.DataFrame()
    import sqlite3
    with sqlite3.connect(str(_get_db_path())) as con:
        return pd.read_sql(
            f"""SELECT l.log_id, l.cliente_id, c.nombre,
                l.tool_llamada, l.status,
                SUBSTR(l.razonamiento,1,90) AS razonamiento,
                l.timestamp
                FROM log_decisiones l
                JOIN clientes c ON l.cliente_id = c.cliente_id
                ORDER BY l.timestamp DESC LIMIT {int(limite)}""",
            con,
        )


def _resolver_escalacion(
    escalacion_id: str, resuelto_por: str = "Supervisor"
) -> None:
    if not _LEVEL3_OK:
        return
    import sqlite3
    from datetime import datetime

    with sqlite3.connect(str(_get_db_path())) as con:
        row = con.execute(
            "SELECT cliente_id FROM escalaciones WHERE escalacion_id=?",
            (escalacion_id,),
        ).fetchone()
        con.execute(
            """UPDATE escalaciones SET estado='resuelto',
               resuelto_por=?, fecha_resolucion=?
               WHERE escalacion_id=?""",
            (resuelto_por, datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             escalacion_id),
        )
        if row:
            cliente_id = row[0]
            pendientes = con.execute(
                """SELECT COUNT(*) FROM escalaciones
                   WHERE cliente_id=? AND estado='pendiente'""",
                (cliente_id,),
            ).fetchone()[0]
            if pendientes == 0:
                con.execute(
                    "UPDATE clientes SET gestionado_humano=0 WHERE cliente_id=?",
                    (cliente_id,),
                )


def _normalizar_resultado_accion(resultado):
    """Normaliza las respuestas de aprobar/cancelar a (ok, mensaje)."""
    if isinstance(resultado, dict):
        ok = bool(resultado.get("ok", resultado.get("success", False)))
        mensaje = (
            resultado.get("mensaje")
            or resultado.get("message")
            or resultado.get("error")
            or str(resultado)
        )
        return ok, str(mensaje)
    if isinstance(resultado, tuple) and len(resultado) >= 2:
        return bool(resultado[0]), str(resultado[1])
    return bool(resultado), str(resultado)


def _mostrar_acciones_pendientes():
    """Panel persistente para aprobar/cancelar cada acción crítica."""
    st.markdown("#### 🛡️ Acciones que requieren aprobación humana")
    st.caption(
        "Las acciones de esta lista todavía no se han ejecutado. "
        "Aprobar ejecuta la herramienta y los argumentos guardados; "
        "no vuelve a consultar al LLM."
    )

    try:
        acciones = _listar_acciones_pendientes()
    except Exception as e:
        st.error(f"No fue posible consultar las acciones pendientes: {e}")
        return

    if acciones is None:
        acciones = []
    if isinstance(acciones, pd.DataFrame):
        acciones = acciones.to_dict("records")

    if not acciones:
        st.success("No hay acciones pendientes de aprobación.")
        return

    for accion in acciones:
        if not isinstance(accion, dict):
            try:
                accion = dict(accion)
            except Exception:
                st.warning("Se encontró una acción pendiente con formato inválido.")
                continue

        accion_id = accion.get("id_accion") or accion.get("accion_id")
        cliente_id = accion.get("cliente_id", "N/D")
        tool_name = accion.get("tool_name", "Herramienta no identificada")
        args_raw = accion.get("args_json", accion.get("args", "{}"))
        razonamiento = accion.get("razonamiento") or "Sin razonamiento registrado."
        creada = accion.get("created_at", accion.get("timestamp", ""))

        try:
            argumentos = json.loads(args_raw) if isinstance(args_raw, str) else args_raw
        except Exception:
            argumentos = args_raw

        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 1])
            with c1:
                st.markdown(f"**Cliente:** {cliente_id}")
                st.caption(f"Acción: `{tool_name}`")
            with c2:
                st.caption(f"Creada: {creada or 'No disponible'}")
                st.caption(f"ID: `{accion_id or 'No disponible'}`")
            with c3:
                st.markdown("<span style='color:#D97706'>● Pendiente</span>",
                            unsafe_allow_html=True)

            st.markdown("**Argumentos que se ejecutarán:**")
            st.json(argumentos)
            with st.expander("Razonamiento del agente"):
                st.write(razonamiento)

            if not accion_id:
                st.error("Esta fila no contiene id_accion; no se puede operar.")
                continue

            col_ap, col_can = st.columns(2)
            with col_ap:
                if st.button(
                    "✅ Aprobar y ejecutar acción guardada",
                    key=f"aprobar_accion_{accion_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        with st.spinner("Ejecutando la acción previamente aprobada..."):
                            resultado = _aprobar_accion_pendiente(accion_id)
                        ok, mensaje = _normalizar_resultado_accion(resultado)
                        st.session_state["l3_accion_msg"] = (
                            "success" if ok else "error", mensaje
                        )
                    except Exception as e:
                        st.session_state["l3_accion_msg"] = ("error", str(e))
                    st.cache_data.clear()
                    st.rerun()

            with col_can:
                if st.button(
                    "❌ Cancelar acción",
                    key=f"cancelar_accion_{accion_id}",
                    use_container_width=True,
                ):
                    try:
                        resultado = _cancelar_accion_pendiente(accion_id)
                        ok, mensaje = _normalizar_resultado_accion(resultado)
                        st.session_state["l3_accion_msg"] = (
                            "success" if ok else "error", mensaje
                        )
                    except Exception as e:
                        st.session_state["l3_accion_msg"] = ("error", str(e))
                    st.cache_data.clear()
                    st.rerun()


# ============================================================
# FUNCIÓN PRINCIPAL DE LA TAB
# ============================================================
def render_tab_cobranza():
    """Renderiza la Tab 6 — Agente de Cobranza."""
    st.header("🚨 Agente de Cobranza — Early Warning System")
    st.markdown(
        "Clientes con **alerta activa** detectados por el modelo EWS "
        "(LightGBM AUC=0.8712). Genera estrategias personalizadas "
        "con RAG + Claude API."
    )

    modelo_ews = cargar_modelo_ews()
    metadata = cargar_metadata_ews()
    coleccion, modelo_emb, config = cargar_rag()

    recursos_ok = True
    if modelo_ews is None:
        st.warning("⚠️ Modelo EWS no encontrado en dashboard/models/modelo_ews.pkl")
        recursos_ok = False
    if coleccion is None:
        st.warning("⚠️ ChromaDB no encontrado. Ejecuta el notebook 10 primero.")
        recursos_ok = False
    if not recursos_ok:
        st.stop()

    # ── Métricas del modelo ────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUC-ROC", "0.8712", help="Discriminación del modelo EWS")
    col2.metric("KS Statistic", "0.5719", help="Separación buenos/malos pagadores")
    col3.metric("Recall", "79.6%", help="% de moras detectadas correctamente")
    col4.metric("Umbral decisión", "0.20",
                help="Justificado por análisis costo-beneficio")
    st.divider()

    # ── Lista de clientes EWS ─────────────────────────────────────────────
    st.subheader("📋 Clientes con Alerta EWS Activa")
    df_riesgo = generar_clientes_riesgo(n_clientes=200)

    col_f1, col_f2, col_f3 = st.columns(3)
    umbral_filtro = col_f1.slider(
        "Probabilidad mínima", min_value=0.20, max_value=0.95,
        value=0.20, step=0.05, format="%.0f%%",
    )
    nivel_filtro = col_f2.selectbox(
        "Nivel de mora",
        options=["Todos", "Preventiva", "Mora leve", "Mora media", "Mora grave"],
    )
    recurrente_filtro = col_f3.selectbox(
        "Tipo de cliente", options=["Todos", "Recurrente", "Nuevo"]
    )

    df_filtrado = df_riesgo[
        df_riesgo["probabilidad_mora"] >= umbral_filtro
    ].copy()

    if nivel_filtro != "Todos":
        df_filtrado = df_filtrado[
            df_filtrado["max_dias_atraso"].apply(
                lambda d: clasificar_nivel_mora(d)[0]
            ) == nivel_filtro
        ]
    if recurrente_filtro == "Recurrente":
        df_filtrado = df_filtrado[df_filtrado["es_cliente_recurrente"] == 1]
    elif recurrente_filtro == "Nuevo":
        df_filtrado = df_filtrado[df_filtrado["es_cliente_recurrente"] == 0]

    st.caption(
        f"**{len(df_filtrado):,}** clientes con alerta activa "
        f"de {len(df_riesgo):,} evaluados"
    )

    df_display = df_filtrado.head(50).copy()
    df_display["Nivel mora"] = df_display["max_dias_atraso"].apply(
        lambda d: clasificar_nivel_mora(d)[2] + " " + clasificar_nivel_mora(d)[0]
    )
    df_display["Prob. mora"] = df_display["probabilidad_mora"].apply(
        lambda x: f"{x:.1%}"
    )
    df_display["Días atraso"] = df_display["max_dias_atraso"]
    df_display["Recurrente"] = df_display["es_cliente_recurrente"].apply(
        lambda x: "✅ Sí" if x else "❌ No"
    )
    df_display["Carga fin."] = df_display["carga_financiera"].apply(
        lambda x: f"{x:.0%}"
    )

    seleccion = st.dataframe(
        df_display[[
            "cliente_id", "Prob. mora", "Días atraso",
            "Nivel mora", "Recurrente", "Carga fin.",
        ]].rename(columns={"cliente_id": "Cliente ID"}),
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="tabla_clientes_riesgo",
    )

    # ═══════════════════════════════════════════════════════════════════════
    # AGENTE DE COBRANZA AUTÓNOMO — LEVEL 3
    # ═══════════════════════════════════════════════════════════════════════
    st.divider()
    st.subheader("🤖 Agente de Cobranza Autónomo — Level 3")

    if not _LEVEL3_OK:
        st.warning(
            "⚠️ Módulo `src/crm` no encontrado. "
            "Completa las fases 1-2 del Agente Level 3 primero."
        )
    else:
        os.environ.pop("SSL_CERT_FILE", None)
        os.environ.pop("SSL_CERT_DIR", None)
        _inicializar_crm()

        col_desc, col_m1, col_m2, col_m3 = st.columns([3, 1, 1, 1])
        with col_desc:
            st.markdown(
                "Agente que ejecuta acciones directamente en el CRM. "
                "En modo autónomo, los casos críticos (etapa judicial, "
                "monto >$50,000 o 5+ intentos fallidos) se detienen y "
                "requieren aprobación humana antes de ejecutar."
            )
        col_m1.metric("Nodos grafo", "7", help="LangGraph StateGraph compilado")
        col_m2.metric("Tools activas", "4",
                      help="registrar_contacto · actualizar_estado · "
                           "escalar_caso · generar_propuesta")
        col_m3.metric("CRM tables", "6",
                      help="Incluye acciones_pendientes para aprobación humana")

        tab_ej, tab_esc, tab_log_d = st.tabs([
            "▶️ Ejecutar agente", "🚨 Escalaciones pendientes",
            "📊 Log de decisiones",
        ])

        # ── Ejecutar agente y lote ────────────────────────────────────────
        with tab_ej:
            col_ctrl, col_tabla = st.columns([1, 2])

            df_clientes = _crm_clientes()

            with col_ctrl:
                modo_autonomo = st.toggle(
                    "⚡ Modo autónomo",
                    value=False,
                    help=(
                        "OFF: modo asistido. ON: modo autónomo con pausa "
                        "obligatoria para acciones críticas."
                    ),
                    key="l3_modo_autonomo",
                )
                st.caption("🟢 Autónomo activo" if modo_autonomo else "🔵 Modo asistido")
                st.divider()

                if df_clientes.empty:
                    st.warning("CRM vacío. Ejecuta init_crm.py primero.")
                else:
                    etiquetas = [
                        f"{r.cliente_id} — {r.nombre[:18]} ({r.etapa_cobranza})"
                        for r in df_clientes.itertuples()
                    ]
                    idx = st.selectbox(
                        "Selecciona cliente CRM", range(len(df_clientes)),
                        format_func=lambda i: etiquetas[i], key="l3_cliente_sel",
                    )
                    cliente_id_l3 = df_clientes.iloc[idx]["cliente_id"]
                    st.divider()

                    if st.button(
                        "▶️ Ejecutar agente", type="primary",
                        use_container_width=True, key="l3_btn_individual",
                    ):
                        with st.spinner(f"Procesando {cliente_id_l3}..."):
                            resultado = _ejecutar_agente(
                                cliente_id_l3, modo_autonomo=modo_autonomo
                            )
                        st.session_state["l3_resultado"] = resultado
                        st.session_state["l3_cliente_id"] = cliente_id_l3
                        st.cache_data.clear()
                        st.rerun()

                    if st.button(
                        "⚡ Lote EWS — 5 clientes",
                        use_container_width=True, key="l3_btn_lote",
                    ):
                        activos = df_clientes[
                            df_clientes["gestionado_humano"] == "✅ Activo"
                        ].head(5)
                        ids_lote = activos["cliente_id"].tolist()

                        if not ids_lote:
                            st.warning("No hay clientes activos en el CRM.")
                        else:
                            barra = st.progress(0, text="Iniciando lote EWS...")
                            resultados_lote = []
                            for i, cid in enumerate(ids_lote):
                                barra.progress(
                                    (i + 1) / len(ids_lote),
                                    text=f"Procesando {cid} ({i + 1}/{len(ids_lote)})...",
                                )
                                res = _ejecutar_agente(
                                    cid, modo_autonomo=modo_autonomo
                                )
                                resultados_lote.append(res.to_dict())
                            st.session_state["l3_lote"] = resultados_lote
                            st.cache_data.clear()
                            st.rerun()

            with col_tabla:
                st.markdown("##### Clientes en el CRM")
                st.dataframe(
                    df_clientes.rename(columns={
                        "cliente_id": "ID", "nombre": "Nombre",
                        "etapa_cobranza": "Etapa", "ews_score": "EWS",
                        "dias_mora": "Mora (días)",
                        "monto_adeudado": "Monto ($)",
                        "gestionado_humano": "Estado",
                    }),
                    use_container_width=True, hide_index=True, height=380,
                )

            
            # Resultado individual: distinguir acciones pendientes de casos
            # que requieren revisión humana, aunque el LLM no proponga herramientas.
            if "l3_resultado" in st.session_state:
                resultado_i = st.session_state["l3_resultado"]
                st.divider()
                st.markdown(
                    f"#### Resultado — {st.session_state.get('l3_cliente_id', '')}"
                )

                requiere_confirmacion = bool(getattr(
                    resultado_i, "requiere_confirmacion", False
                ))
                pendiente = bool(getattr(
                    resultado_i, "pendiente_aprobacion", False
                ))
                accion_pendiente_id = getattr(
                    resultado_i, "id_accion_pendiente", None
                )

                if pendiente:
                    st.warning(
                        "⏸️ **Acción detenida y guardada para aprobación humana.** "
                        "No se ha ejecutado ninguna modificación en el CRM."
                    )
                    st.write(
                        f"**Herramienta propuesta:** `{resultado_i.accion_tomada}`"
                    )
                    st.write("**Argumentos propuestos:**")
                    st.json(resultado_i.argumentos)

                    if accion_pendiente_id:
                        st.info(
                            f"Identificador de la acción pendiente: "
                            f"`{accion_pendiente_id}`. Apruébala o cancélala "
                            "en el panel de acciones pendientes."
                        )

                elif requiere_confirmacion:
                    st.warning(
                        "🛡️ **Este caso requiere revisión humana.** "
                        "Se activó una regla de pausa del agente autónomo, "
                        "pero el LLM no propuso ninguna herramienta. "
                        "Por tanto, no existe una acción para aprobar "
                        "y no se ejecutó ninguna modificación en el CRM."
                    )

                else:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Acción", resultado_i.accion_tomada)
                    c2.metric("Urgencia", resultado_i.urgencia or "—")

                    estado = (
                        "❌ Error" if resultado_i.error
                        else "✅ OK" if resultado_i.resultado_ok
                        else "ℹ️ Sin acción"
                    )
                    c3.metric("Estado", estado)

                    if resultado_i.mensaje_resultado:
                        if resultado_i.resultado_ok:
                            st.success(resultado_i.mensaje_resultado)
                        else:
                            st.info(resultado_i.mensaje_resultado)

                    if resultado_i.error:
                        st.error(f"Error: {resultado_i.error}")

                if resultado_i.razonamiento:
                    with st.expander("📝 Razonamiento del agente"):
                        st.write(resultado_i.razonamiento)

            # Resultado del lote: las filas pausadas siguen pendientes.
            if "l3_lote" in st.session_state:
                st.divider()
                st.markdown("#### Resultado del lote EWS")
                df_lote = pd.DataFrame(st.session_state["l3_lote"])
                columnas = [
                    c for c in [
                        "cliente_id", "accion_tomada", "urgencia",
                        "resultado_ok", "requiere_confirmacion",
                        "pendiente_aprobacion", "id_accion_pendiente",
                        "mensaje_resultado",
                    ] if c in df_lote.columns
                ]
                st.dataframe(
                    df_lote[columnas].rename(columns={
                        "cliente_id": "Cliente",
                        "accion_tomada": "Acción",
                        "urgencia": "Urgencia",
                        "resultado_ok": "Ejecutada OK",
                        "requiere_confirmacion": "Requiere pausa",
                        "pendiente_aprobacion": "Pendiente aprobación",
                        "id_accion_pendiente": "ID acción pendiente",
                        "mensaje_resultado": "Resultado",
                    }),
                    use_container_width=True, hide_index=True,
                )
                c1, c2, c3 = st.columns(3)
                c1.metric(
                    "Ejecutadas OK",
                    sum(bool(r.get("resultado_ok")) for r in st.session_state["l3_lote"]),
                )
                c2.metric(
                    "Errores",
                    sum(bool(r.get("error")) for r in st.session_state["l3_lote"]),
                )
                c3.metric(
                    "Pendientes aprobación",
                    sum(
                        bool(r.get("pendiente_aprobacion"))
                        for r in st.session_state["l3_lote"]
                    ),
                )

            # Mensajes de resultado de aprobar/cancelar.
            mensaje_accion = st.session_state.pop("l3_accion_msg", None)
            if mensaje_accion:
                tipo, mensaje = mensaje_accion
                if tipo == "success":
                    st.success(mensaje)
                else:
                    st.error(mensaje)

            st.divider()
            _mostrar_acciones_pendientes()

        # ── Escalaciones pendientes ───────────────────────────────────────
        with tab_esc:
            st.markdown("##### Escalaciones pendientes de resolución humana")
            st.caption(
                "Al resolver una escalación, se libera el bloqueo automático "
                "del cliente cuando ya no quedan otras escalaciones pendientes."
            )
            df_esc = _crm_escalaciones_pendientes()

            if df_esc.empty:
                st.info("✅ No hay escalaciones pendientes en este momento.")
            else:
                st.caption(f"**{len(df_esc)}** casos pendientes")
                for _, fila in df_esc.iterrows():
                    with st.container(border=True):
                        c1, c2, c3, c4 = st.columns([1, 1, 3, 1])
                        c1.markdown(f"**{fila['cliente_id']}**")
                        c1.caption(fila["nombre"])
                        emoji_nivel = {
                            "legal": "🔴", "supervisor": "🟠", "castigo": "⚫"
                        }.get(fila["nivel"], "🔵")
                        c2.markdown(f"{emoji_nivel} {fila['nivel'].upper()}")
                        c2.caption(str(fila["timestamp"])[:16])
                        c3.markdown(fila["motivo"])
                        if c4.button(
                            "✅ Resolver",
                            key=f"resolver_{fila['escalacion_id']}",
                            use_container_width=True,
                        ):
                            _resolver_escalacion(
                                fila["escalacion_id"],
                                resuelto_por="Supervisor_Dashboard",
                            )
                            st.cache_data.clear()
                            st.rerun()

        # ── Log de decisiones ─────────────────────────────────────────────
        with tab_log_d:
            st.markdown("##### Log de decisiones del agente")
            st.caption(
                "Registro auditable de herramientas, argumentos, resultados "
                "y razonamientos del agente."
            )
            df_log = _crm_log_decisiones(limite=20)

            if df_log.empty:
                st.info("El log de decisiones está vacío.")
            else:
                c1, c2, c3 = st.columns(3)
                c1.metric(
                    "Decisiones exitosas",
                    len(df_log[df_log["status"] == "ok"]),
                )
                c2.metric(
                    "Errores registrados",
                    len(df_log[df_log["status"] == "error"]),
                )
                herramientas = df_log[df_log["tool_llamada"].notna()]["tool_llamada"]
                c3.metric(
                    "Tool más usada",
                    herramientas.value_counts().idxmax() if not herramientas.empty else "—",
                )
                st.dataframe(
                    df_log.rename(columns={
                        "log_id": "ID", "cliente_id": "Cliente",
                        "nombre": "Nombre", "tool_llamada": "Tool",
                        "status": "Status", "razonamiento": "Razonamiento",
                        "timestamp": "Timestamp",
                    }),
                    use_container_width=True, hide_index=True, height=400,
                )

    # ── Panel de estrategia RAG + Claude y chat ────────────────────────────
    st.subheader("🎯 Estrategia de Cobranza")
    filas_sel = (
        seleccion.selection.rows
        if hasattr(seleccion, "selection") else []
    )

    if not filas_sel:
        st.info(
            "👆 Selecciona un cliente de la tabla para generar "
            "su estrategia de cobranza."
        )
        return

    idx_sel = filas_sel[0]
    cliente = df_filtrado.iloc[idx_sel].to_dict()
    nivel, color, emoji = clasificar_nivel_mora(cliente["max_dias_atraso"])

    ca, cb, cc, cd = st.columns(4)
    ca.metric("Cliente", cliente["cliente_id"])
    cb.metric(
        "Probabilidad mora", f"{cliente['probabilidad_mora']:.1%}",
        delta=f"{cliente['probabilidad_mora'] - UMBRAL_EWS:.1%} sobre umbral",
        delta_color="inverse",
    )
    cc.metric("Días de atraso", f"{cliente['max_dias_atraso']} días",
              help=f"Nivel: {nivel}")
    cd.metric(
        "Carga financiera", f"{cliente['carga_financiera']:.1%}",
        help="% del ingreso mensual destinado a la cuota",
    )

    chat_key = f"chat_{cliente['cliente_id']}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        generar = st.button(
            "🤖 Generar Estrategia", type="primary",
            use_container_width=True, key=f"btn_gen_{cliente['cliente_id']}",
        )
    with col_btn2:
        if st.button(
            "🔄 Nueva consulta", use_container_width=True,
            key=f"btn_reset_{cliente['cliente_id']}",
        ):
            st.session_state[chat_key] = []
            st.rerun()

    if generar and not st.session_state[chat_key]:
        with st.spinner(
            "🔍 Consultando base de conocimiento RAG + "
            "generando estrategia con Claude API..."
        ):
            estrategia = generar_estrategia(
                cliente_info=cliente, coleccion=coleccion, modelo_emb=modelo_emb,
            )
            st.session_state[chat_key] = [
                {
                    "role": "user",
                    "content": (
                        f"Genera estrategia para cliente {cliente['cliente_id']} "
                        f"con {cliente['max_dias_atraso']} días de atraso y "
                        f"probabilidad de mora {cliente['probabilidad_mora']:.1%}"
                    ),
                },
                {"role": "assistant", "content": estrategia},
            ]
        st.rerun()

    if st.session_state[chat_key]:
        st.markdown("#### 💬 Conversación con el Agente")
        for mensaje in st.session_state[chat_key]:
            with st.chat_message(mensaje["role"]):
                st.markdown(mensaje["content"])

        pregunta = st.chat_input(
            "Haz una pregunta al agente de cobranza...",
            key=f"chat_input_{cliente['cliente_id']}",
        )
        if pregunta:
            st.session_state[chat_key].append({
                "role": "user", "content": pregunta,
            })
            with st.spinner("Generando respuesta..."):
                respuesta = generar_estrategia(
                    cliente_info=cliente,
                    coleccion=coleccion,
                    modelo_emb=modelo_emb,
                    historial_chat=st.session_state[chat_key],
                )
            st.session_state[chat_key].append({
                "role": "assistant", "content": respuesta,
            })
            st.rerun()
