# CUDA & Azure Flight Analysis

**Universidad de Alcalá · Grado en Matemáticas y Computación**

Sistema de análisis masivo de vuelos comerciales (~500 MB) separado en dos módulos independientes: **`cuda/`** (motor paralelo en GPU) y **`azure/`** (cliente web estático para Azure App Service).

- **Carga rápida de ~500 MB a GPU** pasando de lectura línea a línea con `std::string` a un único `fread` en RAM + parser por punteros y layout **SoA** (14 arrays contiguos) para acceso coalescente en VRAM.
- **Reducción MAX/MIN (Fase 3) de atómicos globales a árbol $O(\log N)$** comparando 5 variantes con `cudaEvent_t` hasta llegar a `reduce6` (basado en la charla de NVIDIA *"Optimizing Parallel Reduction in CUDA"* de Mark Harris, con *warp unrolling* y *grid-stride*).
- **Histograma de aeropuertos directo en GPU (Fase 4)** con tabla hash lock-free de 4.096 cubetas (hash multiplicativo de Knuth, *linear probing* con `atomicCAS` + `atomicAdd`) y compactación paralela.
- **Envío a API desacoplado por `.env`** (`API_URL`, `API_ENDPOINT`, `API_USER`, `API_PASSWORD`, `API_TOKEN`) para probar contra `localhost` o un servidor remoto/Azure sin tocar `kernel.cu`.

---

## Demo en ejecución

![Demo CUDA Flight Analysis](./docs/demo2.gif)

---

## Arquitectura

```mermaid
flowchart LR
    CSV["Airline_dataset.csv (~500 MB)"] --> Parser["Parser CPU (fread + punteros)"]
    Parser --> SoA["GPU SoA (14 columnas)"]
    SoA --> Kernels["4 Fases CUDA (constante, 5 reducciones, hash table GPU)"]
    Kernels -. "POST JSON (curl + .env)" .-> API["API REST (/api/resultados)"]
    API --> UI["azure/ (index.html + script.js + style.css)"]
```

---

## Qué hace cada fase CUDA y análisis de complejidad

Con $N$ = número de filas del CSV (~1,2–1,3 M en ~500 MB), $P$ = hilos activos en GPU, $B = 256$ hilos/bloque, $K$ = filas filtradas y $M = 4.096$ cubetas de la tabla hash:

| Fase | Qué hace | Complejidad temporal | Memoria extra | Clave de rendimiento |
|---|---|---|---|---|
| **Carga CSV → GPU** | Lee ~500 MB con un único `fread`, parsea por punteros (`parseNumber`) y copia 14 columnas a VRAM | $O(S)$ CPU + $O(N)$ PCIe ($S$ = bytes del CSV) | ~$S$ RAM + ~$64 N$ bytes VRAM (14 columnas SoA) | Layout **SoA**: lecturas coalescentes de 128 B por *warp* al tocar solo 1–2 columnas |
| **Fase 1** | Filtra retrasos/adelantos en salida (`DEP_DELAY`) ignorando `NaN` | $O(N/P)$ paralelo ($O(N)$ trabajo) | $O(1)$ | Un hilo por vuelo, sin sincronización entre bloques |
| **Fase 2** | Filtra llegadas (`ARR_DELAY`) y compacta resultados | $O(N/P)$ + contención atómica $O(K)$ | $O(K)$ | Umbral en **`__constant__`** (broadcast a todo el *warp* en caché de constantes) + `atomicAdd` |
| **Fase 3** | MAX/MIN en 5 columnas (benchmark de 5 variantes) | Desde $O(N)$ serializado (`Simple`) hasta **$O(\log N)$** profundidad en `reduce6` (patrón de la charla de NVIDIA *Optimizing Parallel Reduction in CUDA* de Mark Harris) | $O(B)$ `__shared__` por bloque | Pasa de contención atómica global a reducción en árbol secuencial sin *bank conflicts* y con *warp unrolling* (`volatile int*`) sin `__syncthreads()` en los últimos 32 hilos |
| **Fase 4** | Histograma de aeropuertos (origen/destino) | $O(N/P)$ esperado ($O(1)$ por inserción) + $O(M/P)$ compactación | $O(M)$ constante (~48 KB) | Tabla hash lock-free (`atomicCAS` + `atomicAdd`), hash multiplicativo de Knuth y `compact_hash` en `cudaStream_t` |

### Carga optimizada CSV → GPU (por qué no subirlo "a lo bruto")

Leer un CSV de ~500 MB de la forma típica (`std::getline` + `std::stringstream` + `std::string` por cada celda) dispara millones de reservas en memoria en CPU, y si además se sube a GPU sin empaquetar en columnas contiguas, la carga por sí sola se hace eterna antes siquiera de lanzar el primer kernel.

Para evitar ese cuello de botella, `loadCSVDirectToGPU` hace tres cosas:
1. **Una sola lectura de disco (`fread`):** carga el fichero entero en binario dentro de un único `std::vector<char>`, cuenta las líneas en RAM (`std::count`) y reserva el tamaño exacto de los vectores de una sola vez (sin realocaciones).
2. **Parsing por punteros sin `std::string`:** recorre el buffer con aritmética de punteros (`parseNumber`), reservando `strtod` solo para casos raros (`nan` o notación científica).
3. **Transferencia en bloque con layout SoA:** tras aislar el arranque del driver (`cudaFree(0)`), copia las 14 columnas en 14 `cudaMemcpy` contiguos hacia VRAM, dejando los datos ya alineados para lecturas coalescentes de 128 B por *warp*.

### Detalle de las 4 fases

- **Fase 1 — Retrasos/adelantos en salida (`showDepartureDelaysKernel`):** cada hilo inspecciona una fila de `dep_delay`, descarta valores `NaN` y comprueba si supera el umbral indicado (positivo para retrasos, negativo para salidas anticipadas).
  - *Complejidad:* trabajo $O(N)$, tiempo paralelo $O(N/P)$ con profundidad $O(1)$ y memoria extra $O(1)$, sin sincronización entre bloques.

- **Fase 2 — Retrasos/adelantos en llegada (`showArrivalDelaysKernel`):** filtra `arr_delay` guardando el umbral en **memoria constante** (`__constant__ int threshold_constant` vía `cudaMemcpyToSymbol`) para que todo el *warp* lo lea por *broadcast* desde la caché de constantes. Los vuelos que cumplen el criterio se compactan en GPU con `atomicAdd` en arrays de retrasos y matrículas (`tail_num`) antes de copiarlos al host.
  - *Complejidad:* trabajo $O(N)$, tiempo paralelo $O(N/P)$ + contención atómica proporcional al número de aciertos $K$, y memoria extra $O(K)$.

- **Fase 3 — Máximo y mínimo con benchmark de 5 variantes:** trunca primero la columna elegida (`DEP_DELAY`, `ARR_DELAY`, `WEATHER_DELAY`, `DEP_TIME` o `ARR_TIME`) de `float` a `int` (`convertFloatToInt`) y permite comparar 5 implementaciones cronometradas con `cudaEvent_t`:
  1. `MaxMinSimple`: `atomicMax`/`atomicMin` directo en memoria global *(peor caso: hasta $O(N)$ serializado por contención)*.
  2. `MaxMinBasic` y `MaxMinIntermediate`: reducen primero en memoria compartida (`__shared__`, 1 o 3 elementos por hilo) bajando los atómicos globales a $O(N/B)$.
  3. **`reduce6<256>` + `warpReduce6<256>`**: basado en la charla de NVIDIA *"Optimizing Parallel Reduction in CUDA"* (Mark Harris), con bucle *grid-stride*, direccionamiento secuencial sin *bank conflicts* y *warp unrolling* (`volatile int*`) sin `__syncthreads()` en los últimos 32 hilos, iterando hasta `≤10` bloques *(trabajo óptimo $W = \Theta(N)$, profundidad **$O(\log N)$**, memoria $O(B)$ por bloque)*.
  4. `MaxMinFast`: 3 elementos por hilo en registros locales + atómico final.

- **Fase 4 — Histograma de aeropuertos con tabla hash en GPU (`histogram_hash` + `compact_hash`):** si los aeropuertos vinieran numerados de forma contigua (`0, 1, ..., K-1`), bastaría un `atomicAdd(&hist[id], 1)`. Como los `seq_id` del dataset **no son contiguos** y abarcan rangos grandes y dispersos (*sparse*), un array directo malgastaría millones de huecos vacíos en VRAM.
  - Mapeamos cada `seq_id` al intervalo `[0, 4095]` (~48 KB) con el **hash multiplicativo de Knuth** sobre una tabla potencia de 2 (constante basada en la razón áurea que reparte muy bien claves enteras y permite usar máscara de bits en lugar del módulo `%`).
  - Las colisiones y escrituras simultáneas de miles de hilos se resuelven con *linear probing* + **`atomicCAS`** (para reclamar una cubeta vacía `-1`), `atomicAdd` (para incrementar el contador) y `atomicExch` (control de overflow).
  - Además, al registrar un aeropuerto nuevo se guarda el **índice de fila del vuelo** para poder recuperar su **código IATA de 3 letras** (`origin_airport`/`dest_airport`), tal como pide la práctica, y `compact_hash` compacta en paralelo solo las cubetas ocupadas antes de copiar a CPU.
  - *Complejidad:* $O(N/P)$ esperado ($O(1)$ por inserción con factor de carga bajo $\alpha \ll 1$) + $O(M/P)$ en compactación, con memoria extra constante $O(M)$ (~48 KB para $M = 4.096$).

### Tiempos reales medidos (`RTX 3050 Laptop GPU`)

Medidos compilando con `ccc` (`clang++ -O2 --cuda-gpu-arch=sm_86`) a dos escalas: **1.204.825 filas** (`121 MB`) y **14.697.900 filas** (~12,2× más datos):

**1. Carga completa CSV → VRAM (`std::chrono`):**

| Etapa | 1.204.825 filas (121 MB) | 14.697.900 filas (~12,2×) |
|---|---:|---:|
| Lectura de disco (`fread` binario) | 55.2 ms | **501.1 ms** |
| *Parsing* en CPU (punteros, sin `std::string`) | 231.5 ms | **2.620.6 ms** *(~5,6 M filas/s)* |
| Arranque contexto CUDA (`cudaFree(0)`, 1.ª vez) | 144.7 ms | **1.941.7 ms** |
| Reserva + copia `Host → Device` (14 columnas SoA) | 8.9 ms | **96.4 ms** |
| **Total sin arranque en frío (`cudaFree(0)`)** | **295.6 ms** | **3.218.1 ms (~3,22 s)** |

**2. Benchmark de Fase 3 (`cudaEvent_t`):**

| Variante | 1,2M filas (`DEP_DELAY` MAX = `1855`, fría / caliente) | 14,7M filas (`WEATHER_DELAY` MAX = `1165`) | Speedup vs. `Simple` (14,7M) |
|---|---:|---:|---:|
| 1. `MaxMinSimple` (atómico global) | 0.293 ms / 0.143 ms | 1.103 ms | 1.00× |
| 2. `MaxMinBasic` (`__shared__`) | 0.193 ms / 0.130 ms | 0.857 ms | 1.29× |
| 3. `MaxMinIntermediate` (3 elem/hilo `__shared__`) | 0.178 ms / 0.145 ms | 0.841 ms | 1.31× |
| 4. `reduce6` (Harris v6, *warp unrolling*) | 0.193 ms / 0.130 ms | 1.183 ms | 0.93× *(pasadas iterativas + `cudaMalloc` intermedios)* |
| 5. `MaxMinFast` (3 elem/hilo en registros) | **0.169 ms / 0.124 ms** | **0.619 ms** | **1.78×** |

Al escalar de **1,2M a 14,7M filas (12,2× más datos)**, la copia H→D escala de forma lineal (`8.9 ms` → `96.4 ms`) y el kernel más rápido (`MaxMinFast`) solo multiplica su tiempo por ~5× (`0.124 ms` → **`0.619 ms`**) al amortizar el overhead de lanzamiento y saturar mejor la GPU.

**3. Fase 4 (Histograma en GPU sobre 14.697.900 filas, origen, umbral `100.000`):**
- Detecta **409 aeropuertos únicos** en la tabla hash de 4.096 cubetas (factor de carga real $\alpha = 409/4096 \approx 0.10$), con **41 aeropuertos** por encima de 100.000 vuelos (encabezados por `ATL` con `783.942`, `DFW` `545.856`, `DEN` `509.610`, `CLT` `462.090` y `LAX` `460.206`).

---

## Estructura del repositorio

```text
/
├── README.md
├── .gitignore                 ← ignora .env, binarios (.out/.exe) y datasets (.csv)
├── cuda/
│   ├── README.md              ← detalle técnico de kernels y configuración .env
│   ├── kernel.cu              ← parser CSV, SoA, 4 fases CUDA y lector .env
│   ├── .env.example           ← plantilla para localhost o servidor remoto
│   └── backup/
│       └── Source1.cpp.txt
└── azure/
    ├── README.md              ← guía del dashboard web
    ├── index.html
    ├── style.css
    ├── script.js              ← fetch a /api/resultados, filtros y drawer de detalle
    └── archive/
        └── Antigua web Azure.zip
```

---

## Cómo compilar y probarlo

### 1. Configurar `.env` (localhost o remoto)

```bash
cd cuda
cp .env.example .env
```

```env
API_URL=http://127.0.0.1:8000     # Cambiar por URL remota/Azure si aplica
API_ENDPOINT=/api/resultados
API_USER=
API_PASSWORD=
API_TOKEN=
```

### 2. Compilar CUDA

Puedes compilarlo de forma estándar con `nvcc`:

```bash
nvcc -O2 kernel.cu -o flight_cuda
```

Sin embargo, en mi entorno me daba **mejores resultados** compilarlo con mi función **`ccc`** definida en `~/.zshrc` (`clang++ -O2 --cuda-path=/opt/cuda --cuda-gpu-arch=sm_86 -I/opt/cuda/include -L/opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64 -lcudart`, con *fallback* a `/usr/lib/cuda` en Debian/Ubuntu; genera `kernel.out` automáticamente si no pasas `-o`):

```zsh
ccc kernel.cu
```

> `kernel.cu` incluye compatibilidad automática Windows/Linux (`#ifndef _WIN32` mapeando `_fseeki64`/`_ftelli64` a `fseeko`/`ftello`).

### 3. Probar la web de Azure y la API en local (`azure/`)

```bash
cd ../azure
python3 local_server.py
```

Abre `http://127.0.0.1:8000` en el navegador. El servidor sirve el dashboard y acepta `POST`/`GET` en `http://127.0.0.1:8000/api/resultados` (coincide con el valor por defecto de `cuda/.env`), así que al responder `y` en `./kernel.out` verás aparecer tus resultados al recargar la web.

---

## Endpoint REST

- **`POST {API_URL}{API_ENDPOINT}`** (por defecto `http://127.0.0.1:8000/api/resultados`, auth opcional por `API_TOKEN` Bearer o `API_USER`/`API_PASSWORD` Basic): recibe `{usuario, fase, parametros, resultados}` desde `cuda/kernel.cu` (máx. 100 filas por envío, resultados separados por `##`).
- **`GET /api/resultados`**: consumido por `azure/script.js` para pintar KPIs, filtrar por fase/búsqueda y abrir el panel lateral de detalle.

---

## Dataset

- **Fuente:** [Kaggle — US Airline Dataset](https://www.kaggle.com/datasets/shaivyac/us-airline-dataset) (`Airline_dataset.csv`, ~500 MB en la versión completa).
- **Ruta por defecto en `cuda/kernel.cu`:** `C:\Archivos\Airline_dataset.csv` (se puede cambiar al iniciar el programa o desde la opción `1` del menú interactivo).
- El CSV no se incluye en el repositorio por su tamaño (ignorado en `.gitignore`).
