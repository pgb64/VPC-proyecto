# Segmentación de manzanas con visión por computador clásica

Proyecto final de **Visión por Computador I** (Universidad de Alicante).
El objetivo es marcar qué píxeles de una foto de un manzano son manzana, usando
solo técnicas clásicas: espacios de color, filtros, umbralización, clustering y
morfología. No hay redes neuronales ni entrenamiento.

Autores: Carlos Molera Canals, Pablo García Beltrá y Manuel García Romo.

## Cómo funciona

Cada imagen pasa por uno o varios **pipelines** independientes, normalmente uno
para manzanas verdes y otro para rojas, porque cada color se separa mejor del
follaje con técnicas distintas. Cada pipeline tiene tres etapas:

1. **Preprocesado**: limpia la imagen y la lleva a un espacio donde la manzana
   destaque (`noise_removal`, filtros de media, gaussiano, mediana o bilateral,
   `color_conversion` y `channel_selection`).
2. **Segmentación**: decide qué píxeles son manzana (`thresholding`, `kmeans`,
   `gmm` o `watershed`).
3. **Postprocesado**: arregla la máscara con morfología (`morfo`: apertura,
   cierre, dilatación...).

Las máscaras de todos los pipelines se unen con un OR lógico y el resultado se
compara con la máscara real píxel a píxel. Así se obtienen la exactitud,
precisión, recall, F1 e IoU.

Todo se define en un fichero YAML, así que se puede probar una configuración
nueva sin tocar código.

## Estructura

```
dataset/                  # no está en git (ver abajo)
src/
├── main.py               # punto de entrada
├── orchestrer.py         # carga datos, ejecuta pipelines y evalúa
├── tune.py               # búsqueda de parámetros con Optuna
├── configs/              # configuraciones YAML (config_<n>.yaml)
├── pipelines/            # preprocesado, segmentación y postprocesado
├── eval/                 # métricas y visualización de errores
├── data_loading/         # lectura de imágenes, máscaras y YAML
└── documentation/        # memoria en LaTeX
```

## Puesta en marcha

1. Instala las dependencias (Optuna solo hace falta para el modo `tune`):

   ```bash
   pip install -r requirements.txt
   pip install optuna
   ```
2. Descarga el dataset [MinneApple](https://doi.org/10.13020/8ecp-3r13) y
   colócalo en la raíz del repo con esta forma:

   ```
   dataset/
   ├── train/{images,masks}
   └── test/{images,masks}
   ```
3. Ejecuta desde `src/`:

   ```bash
   cd src
   python main.py --config 0 --mode train   # evalúa config_0.yaml en train
   python main.py --config 0 --mode test    # la misma configuración en test
   ```

## Resultados

- Las métricas se añaden a `src/results/metrics/metrics.csv`, una fila por
  ejecución.
- Las visualizaciones se guardan en
  `src/results/apple_segmentation/<config>/<modo>/`. En ellas, verde es acierto
  (TP), rojo es falsa detección (FP), azul es manzana perdida (FN) y negro es
  fondo bien descartado (TN).

## Crear una configuración

Copia un YAML de `src/configs/`, cámbiale `config_name` y ajusta los pasos.
Cada pipeline tiene su `prepro_config`, `sm_config` y `postpro_config`. Los
pasos se aplican en el orden en que aparecen:

```yaml
config_name: mi_config
data:
  img_config: {size: 95, config: {flags: 256}}
pipelines:
  red_apples:
    prepro_config:
      noise_removal: {}
      color_conversion: {name: COLOR_RGB2LAB}
      channel_selection: {ch: 1}
    sm_config:
      thresholding: {thresh: 140, maxval: 255, type: 0}
    postpro_config:
      morfo: {ksize: [5, 5], op: closing, config: {}}
```

Guárdalo como `config_<algo>.yaml` y ejecútalo con `--config <algo>`.

## Ajuste automático (Optuna)

```bash
python main.py --config 0 --mode tune --optuna_config configs/tune/<espacio>.yaml
```

El número de pruebas lo marca el campo `trials` del YAML de búsqueda (el flag
`--trials` no se usa), y conviene pasar siempre `--optuna_config`, porque el
valor por defecto apunta a un fichero que ya no existe. Busca los parámetros que maximizan la métrica indicada en el YAML de búsqueda,
usando solo el conjunto de entrenamiento. La mejor configuración se guarda como
un YAML nuevo, listo para evaluarse en test.

## Búsqueda de configuraciones (rejilla + Optuna)

Todo se lanza desde `src/`.

1. **Rejilla base.** Genera los YAML en `configs/base/`, evalúa todas las
   combinaciones en train y guarda las métricas en `results/base.csv`:

   ```bash
   mkdir -p configs/base
   echo "config,acc,precision,recall,f1,iou" > results/base.csv
   python base.py
   ```

2. **Optuna.** Parte de la mejor config de la rejilla y ajusta sus parámetros.
   Cada prueba se guarda en `results/optuna.csv`:

   ```bash
   echo "trial,acc,precision,recall,f1,iou,g_median,g_k,g_min_center,g_closing,r_filter,r_k,r_min_center,r_dilation" > results/optuna.csv
   python main.py --config configs/optuna/config_base.yaml --mode tune --optuna_config configs/optuna/optuna_base.yaml
   ```

3. **Finales.** Las elegidas están en `configs/final/` (G1–G3 de la rejilla y
   O1 de Optuna). Para evaluarlas en test:

   ```bash
   python main.py --config configs/final/G1.yaml --mode test
   ```

`--config` acepta tanto el sufijo (`0`) como la ruta a un `.yaml`.
