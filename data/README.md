# ORDI Hackathon Challenge — Datos públicos v2

Este ZIP contiene los datos públicos del reto. El notebook se entrega por separado.

## Rango de datos

- Train público: `2006-01-01` → `2025-11-02`
- Horizonte final oculto: `26` pasos semanales
- El test final no incluye fechas en el archivo público. Se entrega como `horizon_step = 1..26`.

## Archivos

- `data/ordi_train_public.csv`: histórico público con `ds`, `y` y columnas auxiliares.
- `data/validation_splits.csv`: folds públicos de validación.
- `data/forecast_horizon.csv`: horizonte final en steps, sin fechas.
- `submissions/submission_template.csv`: plantilla de entrega.

## Entrega

El notebook generará un CSV:

`submissions/<nombre_equipo>_submission.csv`

Formato:

```csv
horizon_step,y_pred,team_name
1,123.45,Mi Equipo
2,124.10,Mi Equipo
...
26,130.00,Mi Equipo
```

Regla principal: no se permite usar directamente los valores reales del target del periodo de test oculto.