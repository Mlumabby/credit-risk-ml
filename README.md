# Riesgo de Default de Tarjeta de Credito — Caso de Estudio de ML aplicado a Banca

Proyecto end-to-end de **analisis predictivo y preventivo** aplicado a riesgo crediticio:
predice que clientes de tarjeta de credito van a caer en default el proximo mes, y define
una politica de contacto preventivo restringida por la capacidad real del equipo de riesgo.

<img width="1904" height="906" alt="risk-ml" src="https://github.com/user-attachments/assets/e5f63001-40d2-4668-a9c8-d80ef7fda025" />


Dataset: [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350) (UCI, 30,000 clientes de tarjeta de credito).

## Que resuelve

- **Predictivo**: modelo (RandomForest) que estima la probabilidad de default de un cliente
  a partir de su comportamiento de pago (atraso reciente, ratio de pago, uso de su cupo de
  credito) — no de variables demograficas.
- **Preventivo**: en vez de esperar a que el cliente entre en default (dañando su score y
  generando mora pa el banco), se identifica el riesgo con antelacion y se contacta pa
  ofrecer refinanciamiento o plan de pago.
- **Restriccion operativa real**: el umbral de decision no se elige por metricas de ML solas,
  sino por costo de negocio Y capacidad real del equipo de cobranza preventiva (no se puede
  contactar al 100% de la cartera "por las dudas").

## Resultados clave

| Metrica | Valor |
|---|---|
| AUC del modelo | 0.737 |
| Variable mas predictiva | Atraso de pago mas reciente (`PAY_0`) |
| Politica recomendada | Contactar al 15% de mayor riesgo de la cartera |
| Ahorro estimado vs. enfoque reactivo | ~39% |

**Insight de equidad**: sexo, educacion y estado civil pesan menos del 8% combinado en la
decision del modelo — el riesgo lo explica el comportamiento de pago, no el perfil
demografico. Argumento relevante frente a reguladores y para justicia del modelo.

## Por que arboles y no redes neuronales

Con datos tabulares y ~30,000 filas, RandomForest generaliza igual o mejor que una red
neuronal, entrena en segundos sin GPU, y — clave en banca — es **interpretable**: se puede
mostrar exactamente que variables llevaron a la decision, algo que reguladores y clientes
pueden exigir y que un modelo de caja negra no ofrece.

## Dashboard interactivo

Un dashboard en Streamlit permite:
- Ajustar la capacidad del equipo de riesgo y los costos de negocio, y ver en vivo el
  umbral optimo recomendado, cuantos clientes contactar y el ahorro estimado.
- Ver la curva de costo total vs. umbral, marcando que umbrales son operativamente
  factibles dada la capacidad disponible.
- Explorar clientes individuales del set de prueba: perfil, probabilidad de default,
  decision del sistema y resultado real.

## Como correrlo

```bash
pip install -r requirements.txt

# 1) Entrena el modelo y genera los datos que usa el dashboard
python src/train.py

# 2) Levanta el dashboard
streamlit run src/app.py
```

## Estructura del repo

```
src/
  train.py   # entrena el modelo, guarda predicciones y feature importance
  app.py     # dashboard interactivo (Streamlit)
data/        # predicciones del set de test + importancia de features (generado por train.py)
models/      # modelo y scaler entrenados (generado por train.py, no versionado)
```

## Supuestos y limitaciones

- Los costos de negocio (`$3,000,000` por default no detectado, `$30,000` por contacto
  innecesario) son valores de referencia — deben reemplazarse por cifras reales del banco
  pa que la recomendacion sea operativamente valida.
- La capacidad del equipo de riesgo (15% de la cartera) es un supuesto ajustable en el
  dashboard, no un dato observado.

## Proximos pasos

- Calibrar costos y capacidad con datos reales de Banco Ripley.
- Monitorear drift del modelo (comportamiento de pago cambia con ciclos economicos).
- Explorar segmentacion adicional (por ejemplo, ofertas de retail cross-sell pa clientes
  de bajo riesgo, aprovechando la sinergia retail + banco del grupo).
