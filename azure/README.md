# Azure Web Results Dashboard

**Universidad de Alcalá · Grado en Matemáticas y Computación**

Interfaz web ligera (sin frameworks) diseñada para **Microsoft Azure App Service** que consume de forma asíncrona la API REST (`GET /api/resultados`) para monitorizar, filtrar e inspeccionar los resultados generados por el motor CUDA.

> Este directorio contiene únicamente el **cliente web para Azure**, desacoplado del motor de cálculo en GPU ([`../cuda/`](../cuda/)) mediante HTTP/JSON.

---

## Arquitectura

```mermaid
flowchart LR
    API["API REST (GET /api/resultados)"] --> JS["script.js (Fetch API + estado global)"]
    JS --> KPIs["Tarjetas KPI (total, usuarios únicos, última hora)"]
    JS --> Filter["Filtros interactivos (fase + búsqueda de texto)"]
    Filter --> Table["Tabla de resultados (index.html)"]
    Table --> Drawer["Drawer de detalles (tarjetas / barras de histograma)"]
    Theme["localStorage (pl2-theme)"] <--> CSS["style.css (soporte claro / oscuro)"]
```

---

## Stack tecnológico

| Capa | Tecnología |
|---|---|
| Estructura | HTML5 semántico (`index.html`) |
| Estilos | CSS3 con *Custom Properties* y soporte `data-theme="dark"` (`style.css`) |
| Lógica cliente | JavaScript Vanilla (ES6+, `fetch`, `async/await`, `localStorage`) (`script.js`) |
| Despliegue | Microsoft Azure App Service |

---

## Estructura del directorio

```text
azure/
├── README.md                  ← documentación de este módulo
├── index.html                 ← estructura del panel (KPIs, tabla, sidebar y drawer)
├── style.css                  ← estilos base, variables CSS y soporte data-theme="dark"
├── script.js                  ← consumo de /api/resultados, KPIs, filtros y drawer de detalles
└── archive/
    └── Antigua web Azure.zip  ← respaldo del paquete original
```

---

## Funcionalidades implementadas

- **Consumo asíncrono de API REST:** consulta `GET /api/resultados` al cargar (`DOMContentLoaded`) y mediante el botón de refresco, renderizando la tabla sin recargar la página.
- **KPIs calculados en cliente:** total de registros recibidos, usuarios únicos (`Set`) y hora de la última ejecución (`fecha`).
- **Filtrado combinado (fase + texto):** barra lateral para filtrar por fase analítica (`1`–`4` o todas) combinada con búsqueda en vivo sobre `usuario` y `parametros`.
- **Panel lateral de detalles (*drawer*):** interpreta el campo `resultados` según la fase:
  - **Fase 4 (Histograma):** divide los elementos por `##` y dibuja barras horizontales proporcionales al máximo de vuelos.
  - **Fase 2 (Llegadas):** divide los elementos por `##` y lista cada aeronave en tarjetas individuales.
  - **Fases 1 y 3:** muestra el resumen textual de ejecución / valor final y tiempo.
- **Soporte de tema persistente:** lectura/escritura de `pl2-theme` en `localStorage` con atributo `data-theme="dark"` en `script.js` y `style.css`.

---

## Contrato de API REST

| Método | Endpoint | Quién lo usa | Descripción |
|---|---|---|---|
| `GET` | `/api/resultados` | `script.js` (frontend) | Devuelve un array JSON de ejecuciones con `usuario`, `fase`, `parametros`, `resultados` y `fecha` (más reciente primero) |
| `POST` | `/api/resultados` | `../cuda/kernel.cu` → backend / `local_server.py` | Inserta una nueva ejecución recibiendo `{usuario, fase, parametros, resultados}` en JSON |

---

## Setup local

1. Arranca el servidor local de pruebas incluido (sirve la web y habilita `POST`/`GET /api/resultados` en `http://127.0.0.1:8000`):
   ```bash
   python3 local_server.py
   ```
2. Abre `http://127.0.0.1:8000` en el navegador y envía datos desde `../cuda/kernel.out` (con `API_URL=http://127.0.0.1:8000` en `.env`).
3. En producción, basta desplegar `index.html`, `style.css` y `script.js` junto al backend de Azure App Service que exponga `/api/resultados`.
