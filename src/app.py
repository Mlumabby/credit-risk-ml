"""
Dashboard interactivo: riesgo de default de tarjeta de credito.

Correr con:
    streamlit run src/app.py
"""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

st.set_page_config(page_title="Riesgo de Default - Tarjeta de Credito", layout="wide")


@st.cache_data
def load_data():
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test_predictions.csv"))
    importance_df = pd.read_csv(
        os.path.join(DATA_DIR, "feature_importance.csv"),
        names=["feature", "importance"],
        header=0,
    )
    return test_df, importance_df


test_df, importance_df = load_data()
y_true = test_df["default"]
y_proba = test_df["prob_default"]
n_clientes = len(test_df)


def metrics_at(threshold, costo_fn, costo_fp):
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    contactados = tp + fp
    recall = tp / (tp + fn) if (tp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    costo = fn * costo_fn + fp * costo_fp
    return dict(tp=tp, fp=fp, fn=fn, contactados=contactados,
                recall=recall, precision=precision, costo=costo)


st.title("Riesgo de Default de Tarjeta de Credito")
st.caption(
    "Dataset: Default of Credit Card Clients (UCI, 30,000 clientes). "
    "Modelo: RandomForest sobre comportamiento de pago (no variables demograficas como factor principal)."
)

# --- Sidebar: parametros de negocio ---
st.sidebar.header("Parametros de negocio")
costo_fn = st.sidebar.number_input(
    "Costo de un default NO detectado ($)", value=3_000_000, step=100_000,
    help="Perdida no recuperada + cobranza judicial de un cliente que cae en default sin haber sido contactado a tiempo."
)
costo_fp = st.sidebar.number_input(
    "Costo de un contacto preventivo innecesario ($)", value=30_000, step=5_000,
    help="Costo de gestion / incentivo de contactar a un cliente que en realidad no iba a caer en default."
)
capacidad_pct = st.sidebar.slider(
    "Capacidad del equipo de riesgo (% de la cartera que puede contactar)",
    0.05, 0.50, 0.15, 0.01,
    help="Restriccion operativa real: cuantos clientes puede gestionar el equipo de cobranza preventiva."
)
capacidad_max = int(n_clientes * capacidad_pct)

# --- Buscar umbral optimo dentro de la capacidad disponible ---
umbrales = np.arange(0.01, 0.90, 0.01)
factibles = []
for t in umbrales:
    m = metrics_at(t, costo_fn, costo_fp)
    if m["contactados"] <= capacidad_max:
        factibles.append((t, m))

if factibles:
    umbral_optimo, metrica_optima = min(factibles, key=lambda x: x[1]["costo"])
else:
    umbral_optimo, metrica_optima = 0.90, metrics_at(0.90, costo_fn, costo_fp)

costo_sin_modelo = y_true.sum() * costo_fn
ahorro = costo_sin_modelo - metrica_optima["costo"]
ahorro_pct = ahorro / costo_sin_modelo if costo_sin_modelo else 0

st.subheader("Recomendacion del sistema")
st.markdown(
    f"Con capacidad pa contactar **{capacidad_max} clientes** ({capacidad_pct:.0%} de la cartera), "
    f"el umbral que minimiza el costo total es **{umbral_optimo:.2f}**."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clientes a contactar", metrica_optima["contactados"])
c2.metric("Defaults detectados", f"{metrica_optima['tp']}/{metrica_optima['tp']+metrica_optima['fn']}",
          f"recall {metrica_optima['recall']:.0%}")
c3.metric("Precision del contacto", f"{metrica_optima['precision']:.0%}")
c4.metric("Ahorro vs. reactivo", f"${ahorro:,.0f}", f"{ahorro_pct:.0%}")

st.caption(
    f"Costo sin modelo (reactivo, banco espera a que el cliente caiga en default): ${costo_sin_modelo:,.0f}. "
    f"Costo con politica recomendada: ${metrica_optima['costo']:,.0f}."
)

st.divider()

left, right = st.columns([1, 1])

with left:
    st.subheader("Que variables predicen el riesgo")
    fig_imp = px.bar(
        importance_df.sort_values("importance"),
        x="importance", y="feature", orientation="h",
        labels={"importance": "Importancia", "feature": "Variable"},
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    st.caption(
        "El riesgo lo explica principalmente el comportamiento de pago "
        "(atraso reciente, ratio de pago, uso del cupo) — las variables "
        "demograficas (sexo, educacion, estado civil) pesan muy poco."
    )

with right:
    st.subheader("Costo total segun umbral elegido")
    costos_curva = []
    for t in umbrales:
        m = metrics_at(t, costo_fn, costo_fp)
        costos_curva.append(dict(umbral=t, costo=m["costo"], contactados=m["contactados"],
                                  factible=m["contactados"] <= capacidad_max))
    curva_df = pd.DataFrame(costos_curva)
    fig_costo = px.line(curva_df, x="umbral", y="costo", color="factible",
                         color_discrete_map={True: "steelblue", False: "lightgray"})
    fig_costo.add_vline(x=umbral_optimo, line_dash="dash", line_color="green")
    st.plotly_chart(fig_costo, use_container_width=True)
    st.caption(
        "Gris = umbrales que exceden la capacidad operativa (contactarian a demasiados clientes). "
        "Linea verde = umbral optimo dentro de lo que el equipo puede gestionar."
    )

st.divider()

st.subheader("Explorador de clientes (set de prueba)")
st.caption("Selecciona un cliente para ver su perfil y la decision del modelo.")

idx = st.selectbox("Cliente (indice)", test_df.index)
row = test_df.loc[idx]

decision = "🔴 CONTACTAR — riesgo de default" if row["prob_default"] >= umbral_optimo else "🟢 SIN ACCION"
real = "Cayo en default" if row["default"] == 1 else "No cayo en default"

c1, c2, c3 = st.columns(3)
c1.metric("Probabilidad de default (modelo)", f"{row['prob_default']:.1%}")
c2.metric("Decision del sistema", decision)
c3.metric("Resultado real", real)

perfil_cols = ["LIMIT_BAL", "AGE", "PAY_0", "AVG_BILL", "AVG_PAY_AMT", "PAYMENT_RATIO", "UTILIZATION"]
fig_row = go.Figure()
fig_row.add_trace(go.Bar(
    x=perfil_cols,
    y=[row[c] for c in perfil_cols],
    marker_color=["crimson" if row[c] > test_df[c].quantile(0.9) else "steelblue" for c in perfil_cols],
))
fig_row.update_layout(title="Perfil del cliente (rojo = top 10% mas alto del dataset en esa variable)")
st.plotly_chart(fig_row, use_container_width=True)
