const API_URL = '/api/resultados';

let datosGlobales = [];
let faseActiva = '';

// Iniciar Tema
if(localStorage.getItem('pl2-theme') === 'dark') document.documentElement.setAttribute('data-theme', 'dark');

function toggleTheme() {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    document.documentElement.setAttribute('data-theme', isDark ? 'light' : 'dark');
    localStorage.setItem('pl2-theme', isDark ? 'light' : 'dark');
}

async function cargarDatos() {
    try {
        const response = await fetch(API_URL);
        datosGlobales = await response.json();
        
        // Actualizar Estadísticas Top
        document.getElementById('st-total').innerText = datosGlobales.length;
        const users = new Set(datosGlobales.map(d => d.usuario)).size;
        document.getElementById('st-users').innerText = users;
        
        if (datosGlobales.length > 0) {
            const lastDate = new Date(datosGlobales[0].fecha);
            document.getElementById('st-time').innerText = lastDate.toLocaleTimeString('es-ES', {hour: '2-digit', minute:'2-digit'});
        }

        filtrarTabla();
    } catch (err) {
        document.getElementById('tablaBody').innerHTML = `<tr><td colspan="5" style="color:red; text-align:center;">Error conectando a Azure: ${err.message}</td></tr>`;
    }
}

function setFase(faseStr) {
    faseActiva = faseStr;
    const btns = document.querySelectorAll('.filter-btn');
    btns.forEach(b => b.classList.remove('active'));
    event.currentTarget.classList.add('active');
    filtrarTabla();
}

function filtrarTabla() {
    const text = document.getElementById('searchInput').value.toLowerCase();
    
    const filtrados = datosGlobales.filter(d => {
        const matchText = (d.usuario || '').toLowerCase().includes(text) || (d.parametros || '').toLowerCase().includes(text);
        const matchFase = faseActiva === '' || String(d.fase) === faseActiva;
        return matchText && matchFase;
    });

    renderTabla(filtrados);
}

function getFaseName(num) {
    if(num == '1') return { name: 'Fase 1: Salida', cls: 'b-1' };
    if(num == '2') return { name: 'Fase 2: Llegada', cls: 'b-2' };
    if(num == '3') return { name: 'Fase 3: Max/Min', cls: 'b-3' };
    if(num == '4') return { name: 'Fase 4: Histograma', cls: 'b-4' };
    return { name: 'Fase ' + num, cls: 'b-1' };
}

function renderTabla(datos) {
    const tbody = document.getElementById('tablaBody');
    if (datos.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center; padding: 40px;">No se encontraron resultados</td></tr>';
        return;
    }

    tbody.innerHTML = datos.map((fila, i) => {
        const infoFase = getFaseName(fila.fase);
        const fechaObj = new Date(fila.fecha);
        const fechaStr = fechaObj.toLocaleDateString() + ' ' + fechaObj.toLocaleTimeString();

        // Guardamos el índice real del array global para pasarlo al botón
        const realIndex = datosGlobales.findIndex(d => d === fila);

        return `
        <tr>
            <td style="font-weight: 500;">${fila.usuario || 'Anonimo'}</td>
            <td><span class="badge ${infoFase.cls}">${infoFase.name}</span></td>
            <td style="font-family: monospace; font-size: 13px;">${fila.parametros || '-'}</td>
            <td>${fechaStr}</td>
            <td><button class="btn-detail" onclick="abrirDrawer(${realIndex})">Ver Detalles</button></td>
        </tr>
        `;
    }).join('');
}

// LÓGICA DEL PANEL LATERAL (DRAWER)
function abrirDrawer(index) {
    const fila = datosGlobales[index];
    const body = document.getElementById('drawerBody');
    
    let html = `<div style="margin-bottom:20px; padding-bottom:15px; border-bottom:1px solid var(--border);">
                  <p style="color:var(--text-muted); font-size:12px;">PARÁMETROS APLICADOS:</p>
                  <p style="font-family:monospace; font-weight:bold;">${fila.parametros}</p>
                </div>`;

    const resRaw = fila.resultados || '';

    if (String(fila.fase) === '4') {
        // ES UN HISTOGRAMA
        if (resRaw.includes('##')) {
            const items = resRaw.split('##');
            let maxVuelos = 1;
            const parsedData = items.map(it => {
                const parts = it.split(': ');
                if(parts.length < 2) return { lbl: it, val: 0 };
                const val = parseInt(parts[1].replace(' vuelos', ''));
                if(val > maxVuelos) maxVuelos = val;
                return { lbl: parts[0], val: val };
            });

            html += `<p style="font-weight:bold; margin-bottom:15px;">Vuelos por Aeropuerto</p>`;
            parsedData.forEach(d => {
                const percent = Math.max((d.val / maxVuelos) * 100, 2); 
                html += `
                <div class="hist-item">
                    <div class="hist-label"><span>${d.lbl}</span> <span>${d.val}</span></div>
                    <div class="hist-bar-bg">
                        <div class="hist-bar-fill" style="width: ${percent}%;"></div>
                    </div>
                </div>`;
            });
        } else {
            html += `<div class="result-card">${resRaw}</div>`;
        }

    } else if (String(fila.fase) === '2') {
        // LISTA DE AVIONES
        if (resRaw.includes('##')) {
            const items = resRaw.split('##');
            html += `<p style="font-weight:bold; margin-bottom:15px;">Aviones Encontrados (${items.length})</p>`;
            items.forEach(it => { html += `<div class="result-card">✈️ ${it}</div>`; });
        } else {
            html += `<div class="result-card">${resRaw}</div>`;
        }
    } else {
        // FASE 1 o 3 (Textos cortos)
        html += `<p style="font-weight:bold; margin-bottom:15px;">Resultado de Ejecución</p>`;
        html += `<div class="result-card" style="font-size:15px;">${resRaw}</div>`;
    }

    body.innerHTML = html;
    document.getElementById('drawerOverlay').classList.add('open');
    document.getElementById('detailDrawer').classList.add('open');
}

function cerrarDrawer() {
    document.getElementById('drawerOverlay').classList.remove('open');
    document.getElementById('detailDrawer').classList.remove('open');
}

document.addEventListener('DOMContentLoaded', cargarDatos);