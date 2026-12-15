# CUDA Flight Analysis — Motor de Análisis Paralelo en GPU

**Universidad de Alcalá · Grado en Matemáticas y Computación**

Motor de procesamiento paralelo en **CUDA C++** para el análisis de grandes volúmenes de datos de vuelos comerciales en CSV (~500 MB). Implementa almacenamiento columnar (**Structure of Arrays, SoA**) en VRAM, parser CSV en CPU sobre buffer único con aritmética de punteros, benchmark de **5 variantes de reducción paralela**, una **tabla hash concurrente lock-free en GPU** y envío opcional de resultados vía API REST configurable mediante `.env`.

> Este directorio contiene exclusivamente el **motor de cómputo paralelo en CUDA**. El cliente web de Azure está separado en [`../azure/`](../azure/).

---

## Arquitectura

```mermaid
flowchart LR
    CSV["Airline_dataset.csv (~500 MB)"] --> Parser["Parser CSV en CPU (buffer único + punteros)"]
    Parser --> SoA["Memoria GPU (Structure of Arrays, 14 columnas)"]
    SoA --> K1["Fase 1: Retrasos salida (DEP_DELAY)"]
    SoA --> K2["Fase 2: Retrasos llegada (__constant__ + atomicAdd)"]
    SoA --> K3["Fase 3: Benchmark MAX/MIN (5 variantes, Harris v6)"]
    SoA --> K4["Fase 4: Histograma (Hash table GPU + atomicCAS)"]
    K1 & K2 & K3 & K4 --> CLI["Resumen y métricas en consola"]
    CLI -. "Opcional (.env)" .-> API["POST {API_URL}{API_ENDPOINT} (JSON)"]
```

### Flujo de ejecución

1. El parser en CPU lee el CSV completo en un único `std::vector<char>` (`fread` binario), cuenta las filas en memoria (`std::count`) y extrae las 14 columnas mediante aritmética de punteros sin `std::string` por celda.
2. Los datos se transfieren a GPU en layout **SoA** (`struct FlightData`), cronometrando por separado lectura de disco, *parsing* en CPU, inicialización del contexto CUDA (`cudaFree(0)`) y reserva + copia `Host → Device`.
3. Desde el menú interactivo se inspeccionan los datos en VRAM y se ejecutan las 4 fases analíticas en GPU.
4. Al finalizar cada fase, el usuario puede enviar opcionalmente el resumen en JSON a una API local (`localhost`) o remota configurada en `.env`.

---

## Decisiones de ingeniería y trade-offs

- **SoA vs. AoS en VRAM:** cada kernel opera sobre 1–2 columnas concretas (`dep_delay`, `arr_delay`, `tail_num`, `origin_seq_id`). Almacenar cada columna de forma contigua garantiza accesos coalescentes por *warp* y evita desperdiciar ancho de banda y caché L1/L2 con columnas no usadas.
- **Buffer único + punteros en CPU:** evita el cuello de botella de millones de `std::getline`, `std::stringstream` y asignaciones de `std::string` en ~500 MB, delegando a `strtod` únicamente formatos numéricos atípicos (notación científica o `nan`).
- **Aislamiento de `cudaFree(0)`:** fuerza la inicialización perezosa del contexto CUDA antes de medir `allocateFlightDataOnGPU` + `cudaMemcpy`, evitando atribuir el tiempo de arranque del driver a la transferencia PCIe.
- **Progresión de reducciones en Fase 3:** compara `MaxMinSimple` (alta contención atómica global) frente a uso de `__shared__` (`MaxMinBasic`, `MaxMinIntermediate`), registros (`MaxMinFast`) y **`reduce6` + `warpReduce6`**, basado en la charla de NVIDIA **"Optimizing Parallel Reduction in CUDA"** (Mark Harris), que elimina la contención atómica y los *bank conflicts* mediante reducción secuencial en árbol $O(\log N)$ con *warp unrolling* (`volatile int*`) sin `__syncthreads()` en los últimos 32 hilos.
- **Tabla hash lock-free con hash de Knuth en GPU (Fase 4):** si los aeropuertos vinieran numerados `0, 1, ..., K-1`, bastaría un `atomicAdd(&hist[id], 1)`, pero los `seq_id` no son contiguos y abarcan rangos muy dispersos (*sparse*), por lo que un array directo malgastaría millones de posiciones vacías en VRAM. En su lugar se mapean al rango `[0, 4095]` (~48 KB) mediante el **hash multiplicativo de Knuth** sobre una tabla potencia de 2 (constante basada en la razón áurea que reparte bien enteros y cambia `%` por máscara de bits). Las colisiones y escrituras concurrentes se resuelven con *linear probing* + `atomicCAS` / `atomicAdd` (y `atomicExch` para overflow), guardando además el índice de fila del vuelo para poder recuperar el **código IATA de 3 letras del aeropuerto** (`origin_airport`/`dest_airport`) que exige la práctica, y `compact_hash` transfiere D2H solo las cubetas ocupadas.
- **Configuración por `.env`:** desacopla el motor HPC del backend/dashboard (`localhost` o Azure) con prioridad `std::getenv` > `.env` > valores por defecto, soporte Bearer/Basic Auth y límite de 100 filas por envío para evitar límites de longitud de comando al invocar `curl`.

---

## Stack tecnológico

| Capa | Tecnología |
|---|---|
| Cómputo GPU | CUDA C++ (`cuda_runtime.h`), `__shared__`, `__constant__`, `cudaEvent_t`, `cudaStream_t`, reducciones a nivel de *warp* (*Harris v6*), tabla hash concurrente (`atomicCAS`, `atomicAdd`, `atomicExch`) |
| Host / CPU | C++ STL (`vector`, `chrono`, `algorithm`, `unordered_map`), parser de bajo nivel por punteros |
| Compilación | `clang++` (función `ccc` en `~/.zshrc`, `sm_86`) / NVIDIA CUDA Toolkit (`nvcc`) |
| Integración API | `curl` (HTTP `POST` JSON), configuración externa mediante `.env` |

---

## Estructura del directorio

```text
cuda/
├── README.md                  ← documentación técnica de este módulo
├── .env.example               ← plantilla de configuración (URL, endpoint y credenciales)
├── kernel.cu                  ← parser CSV, layout SoA, 4 fases CUDA y cliente .env
└── backup/
    └── Source1.cpp.txt        ← copia de respaldo previa del código fuente
```

*(El archivo `.gitignore` está en la raíz del repositorio e ignora `.env`, `cuda/.env`, `*.out`, `*.exe`, `*.o` y `*.csv`.)*

---

## Fases CUDA implementadas

| Fase | Descripción | Técnica GPU principal |
|---|---|---|
| Verificación (opción `5`) | Inspección directa de las primeras 700 filas cargadas en VRAM | `checkDataKernel` (`printf` desde GPU) |
| Fase 1 (opción `6`) | Filtrado de retrasos/adelantos en salida (`DEP_DELAY`) | Filtrado paralelo $O(N/P)$ ignorando `NaN` (`isnan`) |
| Fase 2 (opción `7`) | Filtrado de retrasos/adelantos en llegada (`ARR_DELAY`) | **Memoria constante** (`__constant__` vía `cudaMemcpyToSymbol`) + compactación con `atomicAdd` |
| Fase 3 (opción `8`) | Máximo/mínimo sobre `DEP_DELAY`, `ARR_DELAY`, `WEATHER_DELAY`, `DEP_TIME` o `ARR_TIME` | Truncado `float → int` en GPU (`convertFloatToInt`) + **benchmark de 5 variantes** con `cudaEvent_t` |
| Fase 4 (opción `9`) | Histograma de vuelos por aeropuerto (origen o destino) | `seqIdToIntKernel` + **tabla hash concurrente en GPU** (4.096 entradas, hash multiplicativo de Knuth, *linear probing*, `atomicCAS` + `atomicAdd`) + `compact_hash` + histograma ASCII |

### Variantes comparadas en la Fase 3

1. `MaxMinSimple`: `atomicMax` / `atomicMin` directo sobre memoria global *(alta contención atómica)*.
2. `MaxMinBasic`: carga en memoria compartida (`__shared__`) y comparación con vecinos (`tid-1`, `tid`, `tid+1`) antes del atómico.
3. `MaxMinIntermediate`: 3 elementos por hilo en `__shared__` con combinación por pares (`gid % 2 == 0`, bloque de hasta 288 hilos) para reducir escrituras atómicas.
4. `reduce6<256>` + `warpReduce6<256>`: **reducción paralela optimizada** basada en la charla de NVIDIA *"Optimizing Parallel Reduction in CUDA"* (Mark Harris, variante v6: complejidad en árbol $O(\log N)$ con bucle *grid-stride*, direccionamiento secuencial sin *bank conflicts* y *warp unrolling* en los últimos 32 hilos sin `__syncthreads()` extra) iterativa hasta `≤10` bloques, finalizando en CPU.
5. `MaxMinFast`: 3 elementos por hilo en registros locales + operación atómica global *(lanzada junto al resto al elegir la opción `5` "All")*.

### Análisis algorítmico (Trabajo $W$, Profundidad $D$ y Memoria)

Con $N$ = filas del CSV (~1,2–1,3 M), $S$ = bytes del fichero (~500 MB), $P$ = hilos CUDA activos, $B = 256$ hilos/bloque, $K$ = filas filtradas y $M = 4.096$ cubetas de la tabla hash:

| Operación / Kernel | Trabajo $W$ | Profundidad paralela $D$ | Memoria extra | Cuello de botella / ventaja |
|---|---|---|---|---|
| **Carga CSV + copia SoA** | $O(S + N)$ | Secuencial en CPU + PCIe | ~$S$ RAM + ~$64 N$ B VRAM | 14 arrays contiguos (SoA) → accesos coalescentes de 128 B por *warp* |
| **Fase 1 (`showDepartureDelaysKernel`)** | $O(N)$ | $O(1)$ (sin sync, $O(N/P)$ con $P$ hilos) | $O(1)$ | Puramente *memory-bound*, cero contención |
| **Fase 2 (`showArrivalDelaysKernel`)** | $O(N)$ | $O(1)$ + contención $O(K)$ en `atomicAdd` | $O(K)$ | Umbral en `__constant__` (broadcast en 1 ciclo de caché de constantes) |
| **Fase 3 — `MaxMinSimple`** | $O(N)$ | hasta $O(N)$ por serialización atómica | $O(1)$ | Peor caso: todos los hilos compiten por 1 dirección global |
| **Fase 3 — `MaxMinBasic` / `Intermediate`** | $O(N)$ | $O(N/B)$ atómicos globales | $O(B)$ `__shared__` | Reduce tráfico global y atómicos en un factor de bloque / 3× por hilo |
| **Fase 3 — `reduce6` (*Harris v6*)** | $O(N)$ | **$O(\log N)$** ($O(\log B)$ por bloque) | $O(B)$ `__shared__` | Óptimo en trabajo ($W = \Theta(N)$) y profundidad logarítmica; sin `__syncthreads()` en los últimos 32 hilos |
| **Fase 4 — `histogram_hash`** | $O(N)$ esperado | $O(N/P)$ esperado ($O(1)$ por inserción) | $O(M)$ (~48 KB) | Factor de carga $\alpha \ll 1$ en $M = 4.096$ cubetas; hash de Knuth + `atomicCAS` |
| **Fase 4 — `compact_hash`** | $O(M)$ | $O(M/P)$ | $O(M)$ | Compacta solo cubetas ocupadas antes de copiar a CPU |

### Tiempos reales medidos (`RTX 3050 Laptop GPU`, `1,2M` y `14,7M` filas)

Compilado con `ccc` (`clang++ -O2 --cuda-gpu-arch=sm_86`):

- **Carga CSV → VRAM (`std::chrono`):**
  - **1.204.825 filas (`121 MB`):** disco **55.2 ms** · *parsing* CPU **231.5 ms** · `cudaFree(0)` **144.7 ms** · `cudaMalloc + cudaMemcpy` (14 columnas SoA) **8.9 ms** (**295.6 ms** sin arranque en frío).
  - **14.697.900 filas (~12,2×):** disco **501.1 ms** · *parsing* CPU **2.620.6 ms** (~5,6 M filas/s) · `cudaFree(0)` **1.941.7 ms** · `cudaMalloc + cudaMemcpy` **96.4 ms** (**3.218.1 ms** sin arranque en frío).
- **Fase 3 (`cudaEvent_t`):**
  - **1,2M filas (`DEP_DELAY` MAX = `1855`, fría / caliente):** `Simple` `0.293 / 0.143 ms` · `Basic` `0.193 / 0.130 ms` · `Intermediate` `0.178 / 0.145 ms` · `reduce6` (Harris v6) `0.193 / 0.130 ms` · `Fast` **`0.169 / 0.124 ms`**.
  - **14,7M filas (`WEATHER_DELAY` MAX = `1165`):** `Simple` `1.103 ms` · `Basic` `0.857 ms` · `Intermediate` `0.841 ms` · `reduce6` `1.183 ms` · `Fast` **`0.619 ms`** (**1.78×** vs. `Simple`).
- **Fase 4 (histograma de origen, 14,7M filas, umbral `100.000`):** **409 aeropuertos únicos** en 4.096 cubetas ($\alpha \approx 0.10$), `41` sobre el umbral (top: `ATL` `783.942`, `DFW` `545.856`, `DEN` `509.610`, `CLT` `462.090`, `LAX` `460.206`).

---

## Setup local y compilación

### 1. Configurar `.env` (pruebas en `localhost` o servidor remoto)

```bash
cp .env.example .env
```

```env
# Pruebas locales (por defecto)
API_URL=http://127.0.0.1:8000
# Ejemplo remoto:
# API_URL=https://tu-app.azurewebsites.net

API_ENDPOINT=/api/resultados
API_USER=
API_PASSWORD=
API_TOKEN=
```

### 2. Compilar

```bash
nvcc -O2 kernel.cu -o flight_cuda
```

> **Nota de portabilidad (Windows vs. Linux):** `kernel.cu` incluye compatibilidad automática Windows/Linux (`#ifndef _WIN32` mapeando `_fseeki64`/`_ftelli64` a `fseeko`/`ftello`); la ruta por defecto `C:\Archivos\Airline_dataset.csv` se puede cambiar al arrancar o con la opción `1` del menú.
 
> [!TIP]
> **Troubleshooting**
>
> - **Problemas con `nvcc` o mejor rendimiento con `clang++` (`sm_86`):** en mi entorno (Linux / Arch) me daba mejores resultados compilar con `clang++` usando `clang++ -O2 --cuda-path=/opt/cuda --cuda-gpu-arch=sm_86 -I/opt/cuda/include -L/opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64 -lcudart`, función definida en `~/.zshrc` como `ccc ` (con *fallback* a `/usr/lib/cuda` en Debian/Ubuntu), que genera `<archivo>.out` automáticamente si no se indica `-o`:
>   ```zsh
>   ccc kernel.cu
>   # o especificando salida:
>   ccc kernel.cu -o flight_cuda
>   ```
> - **Los datos no llegan a la web al responder `y`:** comprueba que exista `cuda/.env` apuntando a tu servidor (`API_URL`) o que esté levantado `python3 ../azure/local_server.py` en `http://127.0.0.1:8000`.

---

## API Endpoint (envío opcional de resultados)

| Método | Endpoint | Auth | Descripción |
|---|---|---|---|
| `POST` | `{API_URL}{API_ENDPOINT}` *(por defecto `http://127.0.0.1:8000/api/resultados`)* | Opcional (`API_TOKEN` Bearer con prioridad, o `API_USER`/`API_PASSWORD` Basic Auth) | Envía resumen JSON de la fase ejecutada |

### Ejemplo de payload JSON (Fase 2)

```json
{
  "usuario": "diego",
  "fase": "2",
  "parametros": "Threshold: 30 min, Found: 12",
  "resultados": "N12345: 45 min##N67890: 62 min"
}
```

---

## Dataset

- **Fuente:** [Kaggle — US Airline Dataset](https://www.kaggle.com/datasets/shaivyac/us-airline-dataset) (`Airline_dataset.csv`, ~500 MB con registros de vuelos comerciales: retrasos en salida, llegada, meteorología, matrículas y códigos IATA de aeropuertos).
- **Ruta por defecto en `kernel.cu`:** `C:\Archivos\Airline_dataset.csv` (configurable al arrancar o desde la opción `1` del menú interactivo).
- El CSV **no se incluye en el repositorio** por su tamaño (ignorado en `.gitignore`).
