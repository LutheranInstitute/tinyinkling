---
title: "tinyINKLING — especificación técnica (borrador v0.1)"
subtitle: "Inkling-2-Mini flash split (LookAtMyQuant 3.9+5.6 GB) en una RTX 3050 6 GB Laptop"
author: "Yæl Méndez · #opensourceware · borrador preparado por Hark"
date: "2026-12-01"
lang: es
---

> **Evidence ≠ Authority.** Toda cifra de la tarjeta del modelo o del repositorio LookAtMyQuant es una
> afirmación del autor (*uploader*), no verificada aquí. Las cifras que leí directamente de los archivos
> (`split.json`, encabezados `safetensors`) se marcan **[archivo]**. Lo calculado por mí se marca
> **[derivado]**. Lo que no está medido en la Victus es **estimado** o **por medir**. Ningún número de
> rendimiento en este documento está medido en la RTX 3050.

> **Actualización 2026-12-01 (después del borrador).** El blog de Hugging Face sobre Inkling 2 Mini
> (20 nov 2026) dice **~3B parámetros activos**, no los 5.4B de la tarjeta del uploader; 128 expertos por capa,
> 8 elegidos; capas 6–17 en lazo ×3. El modelo **ya trae un drafter (DSpark)**, así que no hace falta uno propio.
> Hay GGUF oficial (`ggml-org/Inkling-2-Mini-GGUF`, IQ4_NL). Con 32 GB de RAM en la Victus, la línea base a
> vencer es **llama.cpp con `--cpu-moe`**. tinyINKLING solo se justifica si le gana con números medidos.
> Ver `PLAN.md`.

# 0. Nombre (Yael elige)

| Opción | CLI | Por qué | Contra |
|---|---|---|---|
| **tinyINKLING** | `tinyinkling` | Dice exactamente lo que es: un modelo, un formato (`inkling2-split-v2`). Honesto como `tinyCUDA`. | Ligado a un solo modelo. |
| **tinyMOE** | `tinymoe` | Nombra la primitiva general (expertos calientes/fríos). | Promete generalidad que el formato no tiene: hoy solo existe el split de Inkling. |
| **tinySPLIT** | `tinysplit` | Nombra la idea nueva: memoria+disco partidos, tres niveles. | Ambiguo fuera de contexto. |

Recomendación: **tinyINKLING**. Si algún día aparece un segundo modelo con split, la primitiva se extrae a
`tinyMOE` (igual que tinyCUDA salió de tinyGPU: “dos copias se desvían”). En el resto del documento uso
`tinyinkling` como nombre de trabajo.

# 1. Objetivo y no-objetivos

## 1.1 Objetivo

Un paquete de **un archivo** (`tinyinkling.py`, MIT) que:

1. Carga el build `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB` (formato `inkling2-split-v2`,
   revisión HF leída: `5e4fec653bd6de51ff10bb5e1e11b4bdbe09fb45`) **sin convertir archivos**.
2. Mantiene en **VRAM** los 1,059 expertos calientes + atención + cabeza + routers, y trae los 2,013
   expertos fríos bajo demanda: **NVMe → buffer *pinned* en RAM → `cudaMemcpyAsync` → VRAM**, con caché LRU
   en VRAM y solapamiento E/S–cómputo.
3. Es **determinista**: mismo prompt + misma configuración ⇒ tokens y logits idénticos bit a bit, y además
   **invariante a la residencia** (el resultado no depende de qué expertos estaban calientes, en caché o en disco).
4. Trae `doctor`, `bench`, `generate`, `serve`, `info`, `parity` en CLI, al estilo tinyCUDA.
5. Sirve un endpoint **OpenAI-compatible en 127.0.0.1** para que Hermes Agent lo use como *custom endpoint*.
6. Corre en la HP Victus (RTX 3050 6 GB Laptop, Windows); WSL2/Linux es aceptable.

## 1.2 No-objetivos

- No es un servidor multiusuario ni hace *batching* continuo (un flujo, un *lock*, como `runtime_cuda/server.py`).
- No hace visión (el split excluye la torre de visión, según la tarjeta) ni audio.
- No cuantiza, no re-empaqueta, no entrena routers. Lee el split tal como está publicado.
- No soporta otros modelos ni otros splits.
- No usa GPUDirect Storage, no usa servicios pagos, no alquila GPU. Todo local.
- No promete velocidad: existe para que el split corra en una tarjeta de 6 GB donde hoy no corre.
- DSpark (decodificación especulativa) queda fuera de v1.

# 2. Por qué (la brecha)

- La tarjeta del split dice que corre en `runtime_mlx` (macOS) y `runtime_swift` (iOS/macOS) **[tarjeta]**.
- `runtime_cuda/` soporta los packs completos de 3.9 / 4.7 / 5.4 / 8.9 / 11.2 / 12.8 GB **[README de runtime_cuda]**,
  y carga todo el pack en el dispositivo. No hay *split store* en CUDA: no existe el camino
  “expertos fríos en disco” para NVIDIA. En el árbol de `runtime_cuda/` que leí no hay ningún archivo
  de split; el único lector de `layer_XX_cold.bin` está en `runtime_swift/.../InklingSplit.swift` y
  `runtime_mlx/inkling/split.py`.
- En 6 GB de VRAM el pack de 8.9 GB no cabe, y los packs que sí caben (3.9 / 4.7 / 5.4 GB) son los de
  menor calidad. La tarjeta afirma que el split de 3.9 GB residentes conserva 78.78% macro-4 contra
  46.68% del pack de 3.9 GB todo-en-RAM **[tarjeta, no verificado]**. Si eso se sostiene, el split es la
  mejor calidad que cabe en esta tarjeta.
- **La capacidad ya está. Falta la ruta.** (El mismo argumento de tinyCUDA.)

# 3. Lo que leí: el formato, de los archivos

## 3.1 Arquitectura relevante (`config.json` **[archivo]**)

- 24 capas físicas, `hidden_size` 2304, 24 cabezas Q, 8 cabezas KV, `head_dim` 128, vocab 201,024
  (200,058 sin relleno).
- MoE: 128 expertos por capa, top-8, `intermediate_size` 1152, router sigmoide con sesgo, `route_scale` 8.0.
- **Bucle**: capas 6–17 se recorren 3 veces ⇒ **48 visitas por token** (6 + 12×3 + 6). Cada visita tiene su
  propio slot de KV (confirmado en `runtime_cuda/inkling/model.py`: “one KV + 4 conv-state cache slot per visit”).
- Atención: 20 capas locales (ventana 1024) y 4 globales (5, 11, 17, 23) ⇒ **8 visitas globales y 40 locales**
  **[derivado]**.

## 3.2 El split (`split.json` **[archivo]**)

| Campo | Valor |
|---|---|
| `format` | `inkling2-split-v2` |
| `source` | `…LookAtMyQuant-8.9GB@ce249fc3…+stage2_arm2c` |
| `kept_experts` / `kept_bytes` | 1,059 / 2,598,511,104 B |
| `cold_experts` / `cold_bytes` | 2,013 / 5,353,422,336 B (5,372,624,896 B con relleno a página) |
| `cache_bytes` (LRU por defecto) | 256,000,000 B |
| `page` | 16,384 B |
| `embed` | `embed_int8.bin`, 200,058 × 2304 int8 + escalas fp16 por fila |
| `l18` | PKM 1M slots + 2 árboles oblicuos, en `l18_memory_flash.bin` (mmap) |
| `dual_routers` | `routers_effort0.safetensors` + marcador de 10 token ids |

- Expertos calientes por capa: `[56, 61, 60, 70, 72, 63, 52, 41, 41, 40, 35, 42, 48, 39, 45, 38, 43, 31, 34, 24, 31, 30, 31, 32]`.
- **Registro frío**: un experto por registro; `off` alineado a 16 KiB (verificado: todos), `len` **no**
  múltiplo de página ⇒ leer `ceil(len/16384)·16384`. Disposición, de `InklingSplit.swift::buildEntry`:
  `[gu.codes (u32) | gu.scales | dn.codes (u32) | dn.scales]`; escalas fp16 para trellis, u8 (E4M3) para
  NVFP4; el `outer` fp32 de NVFP4 vive en `split.json`, no en el registro.

Solo hay **7 tamaños distintos** de registro **[archivo]** (media 2.66 MB, máximo 4.48 MB):

| `len` (B) | expertos |
|---:|---:|
| 1,999,872 | 732 |
| 2,331,648 | 351 |
| 2,995,200 | 513 |
| 3,326,976 | 64 |
| 3,488,256 | 217 |
| 3,990,528 | 91 |
| 4,478,976 | 45 |

- Formatos de los fríos: `ht2`, `ht3`, `rtr4` (trellis) y `nvfp4` (fid 7).
- Expertos calientes en `layer_XX_packed.safetensors` como *slabs* por formato, p. ej. capa 0:
  `gu_ht2_codes U32[56,2304,144]`, `dn_ht2_codes U32[46,2304,72]`, `dn_ht3_codes U32[10,2304,108]`; el
  índice dentro del slab es `loc` en `split.json`. **No hay `gu_map`/`dn_map` en el archivo** (los packs
  CUDA sí los tienen): el mapa se construye desde `split.json`.

## 3.3 Lo residente, sumado de los encabezados `safetensors` **[archivo]**

| Pieza | Bytes |
|---|---:|
| 24 × `layer_XX_packed` — expertos calientes | 2,598,677,364 |
| 24 × `layer_XX_packed` — atención (q/k/v/o/gate/rel) + signos | 429,468,416 |
| `head_packed.safetensors` (cabeza LM, 8 buckets) | 196,690,268 |
| `steering.safetensors` (499 tensores, routers fp32 Stage-2) | 121,760,768 |
| `l18_memory_ram.safetensors` | 13,847,030 |
| `luts.safetensors` | 33,856 |
| **Total residente** | **≈ 3.361 GB** |

Coincide con la tarjeta: 3.347 GB + 0.014 GB L18 = 3.361 GB. `routers_effort0` (14,168,064 B) se
intercambia en sitio; no suma.

# 4. Presupuesto de memoria

Notación: GB = 10⁹ B, MiB = 2²⁰ B. 6 GB de VRAM nominal = 6 GiB = 6.44 GB; lo **usable** bajo
WDDM/Optimus es menor y es **por medir** con `cudaMemGetInfo` en `doctor`.

## 4.1 VRAM (6 GB) — decodificación, contexto 4K

| Concepto | GB | Origen |
|---|---:|---|
| Contexto CUDA + NVRTC/cuBLAS + *allocator* | 0.30–0.50 | **estimado**, por medir |
| 1,059 expertos calientes | 2.599 | **[archivo]** |
| Atención + signos (24 capas) | 0.429 | **[archivo]** |
| Cabeza LM | 0.197 | **[archivo]** |
| Steering + routers fp32 | 0.122 | **[archivo]** |
| L18 RAM (PKM proyecciones + árboles) | 0.014 | **[archivo]** |
| LRU de expertos fríos (por defecto) | 0.256 | **[archivo]** `cache_bytes` |
| KV 4K: 8 globales fp16 (128 MiB) + 40 anillos locales de 1024+512 celdas (240 MiB) | 0.386 | **[derivado]** |
| Doble buffer de llegada en dispositivo (2 × 4,489,216 B) | 0.009 | **[derivado]** |
| Activaciones, *scratch*, logits del último token (prefill en trozos de 512) | 0.05–0.15 | **estimado** |
| **Subtotal** | **≈ 4.36–4.66** | |
| Opcional: `l18_memory_flash.bin` entero en VRAM | +0.229 | **[archivo]** |
| Opcional: tabla de embeddings int8 en VRAM | +0.461 | **[archivo]**; por defecto se queda en host |

Aritmética del KV **[derivado]**: por visita y token, K+V = 2 × 8 cabezas × 128 × 2 B = 4 KiB.
Globales: 8 visitas × ctx × 4 KiB. Locales: 40 visitas × (1024 + trozo de prefill) × 4 KiB (anillo, como
`Inkling2Cache` de `runtime_cuda`, que documenta 32 KiB/token fp16, 17 KiB `q8_0`, 9 KiB `q4_0` para las globales).

| Contexto | Globales fp16 | Globales `q8_0` | Locales (trozo 512) | Total fp16 | Total `q8_0` |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 128 MiB | 68 MiB | 240 MiB | 368 MiB | 308 MiB |
| 8,192 | 256 MiB | 136 MiB | 240 MiB | 496 MiB | 376 MiB |
| 16,384 | 512 MiB | 272 MiB | 240 MiB | 752 MiB | 512 MiB |
| 32,768 | 1024 MiB | 544 MiB | 240 MiB | 1264 MiB | 784 MiB |

**Margen estimado: ~1.8–2.1 GB** sobre los 6.44 GB nominales, antes de restar lo que reserve el driver (por medir).
Uso propuesto del margen, en este orden: (1) contexto 8K, (2) LRU en VRAM de 256 MB → 0.75–1 GB,
(3) L18 en VRAM. Con `q8_0` en las globales se llega a 16K. Las celdas viejas pueden derramarse a RAM
*pinned* como hace `LAMQ_CUDA_KV_VRAM_CELLS`.

> **Discrepancia sin resolver.** La tarjeta dice “0.52 GB de trabajo incluye 256 MB LRU + 16K KV”.
> Con mi aritmética, 16K de KV fp16 son 752 MiB (512 si se comparte KV entre pasadas del bucle, opción
> `shared_loop_kv` de `runtime_cuda`). No cuadra con 0.52 − 0.256 ≈ 0.26 GB salvo que MLX use KV
> comprimido o compartido. **Por verificar** leyendo `runtime_mlx/inkling/model.py`; no afecta el diseño,
> sí el presupuesto de contexto largo.

## 4.2 RAM del host

| Concepto | GB | Origen |
|---|---:|---|
| Python + CuPy/PyTorch + tokenizer | 0.5–1.5 | **estimado** (depende de la vía, §6) |
| `embed_int8.bin` (mmap, solo páginas tocadas) | ≤ 0.461 | **[archivo]** |
| `l18_memory_flash.bin` (mmap, si no va a VRAM) | ≤ 0.229 | **[archivo]**; la tarjeta dice ~8.3 KB/token leídos |
| Anillo de buffers *pinned* de llegada (8 × 4.49 MB) | 0.036 | **[derivado]** |
| Carga transitoria (capa por capa, la mayor ≈ 0.13 GB de `layer_XX_packed`) | ~0.15 | **[derivado]** |
| **Opcional — Nivel 2: caché de fríos en RAM** | 0 – 5.37 | por medir: depende de la RAM de la Victus |

RAM total de la Victus: **por medir** (`doctor` la reporta). Si hay 16 GB o más, la caché de fríos en RAM
(o simplemente la caché de páginas del SO) puede absorber casi todo el tráfico de disco después del calentamiento.
En WSL2 la VM tiene su propio tope de memoria (configurable en `.wslconfig`); verificar el valor efectivo con `free -g`.
NVIDIA documenta que en WSL “la memoria de sistema *pinned* disponible para las aplicaciones es limitada”
(CUDA on WSL User Guide, §4.1): por eso el diseño **no fija 5 GB de RAM**, solo un anillo pequeño de staging.

## 4.3 NVMe

| Archivo | GB | Patrón |
|---|---:|---|
| `layer_00..23_cold.bin` | 5.373 | lecturas aleatorias de 2.0–4.5 MB, alineadas a 16 KiB |
| `l18_memory_flash.bin` | 0.229 | mmap, lecturas pequeñas |
| `embed_int8.bin` | 0.461 | mmap, 1 fila (2.3 KB) por token |
| Resto (residentes + metadatos) | ~3.4 | lectura secuencial una vez al cargar |
| **Descarga total** | **9.46** | API de HF `usedStorage` 9,463,889,712 B **[archivo]** |

## 4.4 Tráfico por token de los expertos fríos

La tarjeta afirma **33.8 MB/token** de lecturas frías con routers Stage-2 (96.83% de aciertos RAM + LRU 256 MB),
y 18–82 MB/token en el iPhone según el prompt **[tarjeta, no verificado]**. Con media de 2.66 MB por registro,
33.8 MB/token ≈ **12.7 lecturas por token** repartidas en 48 visitas **[derivado]**.

| Ancho de banda efectivo | 33.8 MB/token | 81.8 MB/token (peor caso iPhone, código `effort=0`) |
|---|---:|---:|
| NVMe 2 GB/s | 16.9 ms | 40.9 ms |
| NVMe 3 GB/s | 11.3 ms | 27.3 ms |
| NVMe 5 GB/s | 6.8 ms | 16.4 ms |
| PCIe H2D 6 GB/s | 5.6 ms | 13.6 ms |
| PCIe H2D 12 GB/s | 2.8 ms | 6.8 ms |

Todo **[derivado]** a partir de la cifra del autor. Las velocidades reales de la Victus (modelo de NVMe,
generación y ancho del enlace PCIe de la GPU) son **por medir** en M0.

## 4.5 Cota de cómputo (para no engañarnos)

Bytes leídos de VRAM por token **[derivado, aproximado]**: atención por visita sumada sobre las 48 visitas
≈ 0.89 GB; expertos 8 × 48 × ~2.5 MB ≈ 0.96 GB; routers fp32 48 × 1.18 MB ≈ 0.06 GB; cabeza 0.20 GB.
Total ≈ **2.1 GB/token**. El ancho de banda de VRAM de la RTX 3050 Laptop es **por medir** (las fichas
varían por variante). A ~170–190 GB/s, el techo teórico sería ~11–12 ms/token (~80–90 tok/s) antes de
contar la decodificación de trellis, las 48 sincronizaciones de routing y las lecturas frías.
Cualquier tok/s real es **por medir**; no lo prometo.

# 5. Ruta de datos de un fallo de experto frío

## 5.1 Niveles

| Nivel | Dónde | Contenido | Política |
|---|---|---|---|
| T0 | VRAM, estático | 1,059 calientes + atención + cabeza | cargado una vez, nunca se expulsa |
| T1 | VRAM, LRU | fríos traídos recientemente | LRU por *tick*, con *pinning* del conjunto de la visita actual |
| T2 | RAM host | anillo *pinned* de staging (+ caché opcional de fríos, paginable) | FIFO del anillo; caché opcional LRU |
| T3 | NVMe | `layer_XX_cold.bin` | lectura directa alineada a 16 KiB |

## 5.2 Paso a paso (decodificación, una visita *v*)

1. Router de la visita *v* en GPU (sigmoide + sesgo + top-8, como `route_top8`). Copia D2H de 8 ids
   (32 B). **Esta es la sincronización inevitable**: hay que saber qué expertos leer. 48 por token.
2. Clasificar los 8: `kept` (T0) → `cached` (T1) → `miss`. Contadores `calls/kept/cached/reads/bytesRead`
   con los mismos nombres que `InklingSplitStore.Stats` de Swift, para comparar números.
3. Por cada `miss`, en orden de `off` creciente (como Swift: lecturas en orden de archivo):
   - Hilo de E/S: `pread` de `ceil(len/16384)·16384` bytes desde `off` a un buffer *pinned* del anillo.
   - Al completar: `cudaMemcpyAsync(H2D)` en `stream_io` al slot T1 destino; registrar `event_ready[slot]`.
4. Mientras tanto, en `stream_compute`: ejecutar los expertos `kept`/`cached` de la visita.
5. `stream_compute` espera `event_ready` de cada `miss` y lo ejecuta.
6. **Suma en orden fijo** (ver §7): las 8 contribuciones se acumulan siempre en el orden del top-k
   (rango del router), sin importar en qué nivel estaba cada experto.
7. Admisión a T1: en decodificación, todo `miss` entra. En prefill, regla de Swift: entra si la capa
   está en el bucle y el experto sirvió ≥ 3 tokens del trozo, o si sirvió al último token.

## 5.3 Prefetch (opcional, solo afecta el tiempo)

Ninguna de estas heurísticas cambia los números; solo adelanta lecturas. Se miden por tasa de acierto:

- **P1 — lookahead del router**: aplicar el router de la visita *v+1* al estado oculto actual
  (128×2304, barato) y lanzar lecturas especulativas de sus top-*k* fríos.
- **P2 — bucle**: lo que eligió la pasada *p* en la capa *L* predice la pasada *p+1* en la misma capa.
- **P3 — temporal**: lo que eligió el token anterior en la misma visita.

Presupuesto: un máximo de lecturas especulativas por visita; nunca expulsan expertos de la visita actual.

## 5.4 Asignación del LRU en VRAM

Los kernels de `runtime_cuda` (`MoESideGEMV`) indexan expertos por *(slab de formato, índice local)* con
tablas `slab_of`/`loc_of` en el dispositivo. Diseño propuesto: **cada slab de formato se reserva con filas
extra** (calientes de ese formato + slots LRU de ese formato), por lado (`gu`, `dn`). Traer un frío =
copiar su mitad `gu` al slot libre del slab de su `fid_gu`, su mitad `dn` al de su `fid_dn`, y escribir
dos enteros en `loc_of`. **El kernel no cambia**: frío y caliente pasan por el mismo código, que es lo que
hace posible la invariancia de residencia. Formatos de los fríos: 3 trellis + NVFP4, dentro del límite de
4 slabs trellis + 1 NVFP4 de `MoESideGEMV`. El reparto inicial del presupuesto entre formatos sigue la
proporción de bytes fríos por formato (calculable de `split.json`); luego se ajusta con lo medido.

## 5.5 Prefill

Como `callPrefill` de Swift: agrupar los `N × 8` pares (token, experto) por experto; cada frío se lee
**una vez por visita por trozo**; doble buffer para solapar lectura y cómputo. Tamaño de trozo fijo por
configuración (cambiarlo puede cambiar el redondeo; ver §7).

## 5.6 Router dual y L18

- `effort=0`: detectar el marcador `[200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010]`
  antes del primer `<|message_user|>` (200000), intercambiar en sitio los 24 routers fp16 de
  `routers_effort0.safetensors` y saltar L18 (`bypass_l18_on_effort0: true`). Modos `auto | he | effort0`
  con el mismo nombre que `LAMQ_SPLIT_ROUTER_MODE`.
- L18 (después de la capa 18, una vez por token): v1 la porta tal cual desde `InklingL18FlashMemory`
  (Swift), en CPU con NumPy sobre el mmap, incluido el *top-k* estable por índice. Mover a GPU es una
  optimización posterior con su propio test de paridad.

# 6. Qué reutilizar y qué escribir

## 6.1 La decisión de fondo (D1 — Yael decide)

| | Vía A: “adaptador split” sobre `runtime_cuda` | Vía B: puerto CuPy puro (estilo tinyCUDA) |
|---|---|---|
| Dependencias | PyTorch + Triton + `runtime_cuda` (MIT) fijado a un commit | CuPy + NumPy (+ `tokenizers`, `jinja2`) |
| Sistema | **WSL2/Linux** (Triton no tiene soporte oficial en Windows nativo) | Windows nativo o WSL2 |
| Qué escribimos | split store, E/S, LRU, cargador `safetensors`→estructuras de `runtime_cuda`, `SplitPackedMoE`, embedding int8 en host, L18, CLI, tests | todo lo de A + puerto de los kernels trellis/NVFP4/RHT, atención, conv, gates, cabeza |
| Tamaño del archivo | ~800–1,200 líneas (**estimado**) | ~2,500–4,000 líneas (**estimado**) |
| Ancla numérica | las mismas funciones que el pack CUDA oficial | hay que demostrar paridad kernel por kernel |
| Riesgo | acoplado a APIs internas de `runtime_cuda` que pueden cambiar | volumen de trabajo; error de puerto |

**Recomendación: Vía A para M1–M3**, Vía B como M4 opcional. Razón: la Vía A llega antes a un modelo
completo funcionando y su aritmética es la de los kernels ya probados del autor; la Vía B es la que
respeta “una dependencia, Windows nativo”, pero sin la A no hay contra qué medirla. “Un archivo” se
mantiene en ambas: en la A el archivo importa `runtime_cuda` como dependencia, no lo copia.

## 6.2 Reutilizar (MIT, © 2026 Shin Megami Boson)

| Pieza | Archivo de origen | Uso |
|---|---|---|
| GEMV trellis/LM/NVFP4 para decode, MoE en un lanzamiento | `runtime_cuda/inkling/gemv.py` (`MoESideGEMV`, `DenseStageGEMV`, `packed_gemv`, `nvfp4_gemv`) | expertos calientes **y** fríos, atención |
| Matmul empacado para prefill, agrupación por experto | `runtime_cuda/inkling/triton_kernels.py` (`packed_matmul`, `group_by_expert`) | prefill |
| Hadamard aleatorizado | `runtime_cuda/inkling/rht.py`, `formats.py` (`rht_in`, `rht_out`) | rotaciones |
| Decodificadores de referencia (PyTorch, exactos) | `runtime_cuda/inkling/formats.py` (`decode_trellis`, `decode_lm`, `decode_nvfp4`) | **oráculo** de tests |
| Capa, atención, KV de 48 visitas, conv, gates de mensaje | `runtime_cuda/inkling/model.py` (`PackedDecoderLayer`, `Inkling2Cache`) | todo lo que no es MoE |
| Tablas de *tuning* por GPU | `runtime_cuda/inkling/tuning*` | la 3050 no tiene tabla medida; `python -m runtime_cuda.tune` en la Victus (M2) |
| Parser de salida (razonamiento, tool calls), plantillas | `runtime_mlx/server.py` (`OutputParser`, `normalize_messages`, `request_tools`), como lo usa `runtime_cuda/server.py` | `serve` |
| Lógica del split (formato, LRU, admisión, router dual, L18) | `runtime_swift/.../InklingSplit.swift`, `runtime_mlx/inkling/split.py` | se **porta** (no se importa: Swift/MLX) |

Candidato a revisar: `runtime_cuda/inkling_cuda/matvec.ptx` (PTX nativo, 5 KB) se podría cargar con
`cupy.RawModule` en la Vía B. No revisé qué formatos cubre.

## 6.3 Escribir

1. `SplitManifest` — parser de `split.json` (estructuras del `InklingSplitManifest` de Swift).
2. `read_safetensors_header` / `load_safetensors` — lector mínimo propio (encabezado JSON + offsets); sin dependencia.
3. `ColdStore` — descriptores por capa, backends de E/S (§8), anillo *pinned*, hilo de E/S, estadísticas.
4. `ExpertLRU` — slots por (lado, formato), *tick*, *pinning* del conjunto de la visita, reglas de admisión.
5. `SplitPackedMoE` — sustituto de `PackedMoE`: router, clasificación, lecturas, actualización de `loc_of`, orden fijo de suma.
6. `Int8HostEmbed` — reemplaza la tabla bf16 densa de 0.9 GB que construye `runtime_cuda` (`_build_embedding`) por
   filas int8 del mmap → GPU (2304 floats por token).
7. `L18FlashMemory` — puerto de Swift a NumPy.
8. `RouterSwitch` — detección del marcador y swap en sitio.
9. CLI y servidor (§9, §10).
10. `make_synthetic_split()` — genera un split diminuto y válido (2–3 capas, pocos expertos, códigos aleatorios con
    semilla) para tests sin descargar 9.46 GB, al estilo de `runtime_mlx/test_inkling.py`.

# 7. Determinismo

**Postura:** la reproducibilidad es parte de la especificación, no un efecto colateral.

1. **Repetición**: mismo prompt, misma configuración ⇒ mismos tokens y mismos logits bit a bit, en el mismo
   proceso y en procesos nuevos (como tinyCUDA: “5 repeats and 2 fresh contexts, all byte-identical”).
   Medios: sin atómicos en reducciones; configuración de bloques fija por GPU (la tabla de *tuning* se
   congela y se guarda, nunca se auto-ajusta en caliente); `torch.compile` con formas simbólicas como ya
   hace `runtime_cuda` (su comentario explica que formas especializadas redondean distinto) o
   `LAMQ_CUDA_COMPILE=0`.
2. **Invariancia de residencia** (nueva, propia del split): el resultado es idéntico con LRU = 0, 256 MB y
   1 GB, con y sin prefetch, con caché T2 encendida o apagada. Medios: mismo kernel para caliente y frío (§5.4)
   y **orden fijo de acumulación** por rango del top-k. Nota: Swift suma primero calientes+caché y después los
   leídos, así que su suma en flotante depende de la residencia; aquí se evita a propósito.
3. **Lo que sí puede cambiar números** y por eso queda fijado en el “contrato” de cada corrida: tamaño de trozo
   de prefill, modo de KV (`fp16`/`q8_0`), modo de router (`auto`/`he`/`effort0`), versión de driver/CUDA/Triton.
   `bench` y `parity` los imprimen en su JSON.

**Paridad (en orden de fuerza):**

| Nivel | Contra qué | Criterio |
|---|---|---|
| K — kernels | decodificadores de referencia `formats.py` (float64) sobre datos sintéticos | error relativo < 1e-5 por matvec; decodificación de pesos **exacta** |
| S — sintético | modelo split diminuto vs referencia NumPy float64 | 100% de tokens greedy iguales en N pasos; logits cercanos |
| R — residencia | el mismo motor con LRU/prefetch/T2 distintos | **bit a bit** |
| M — Mac | fixtures greedy del split en MLX (la tarjeta reporta 304/304 Swift vs MLX en 6 prompts) | 100% de tokens; en divergencia, reportar paso y margen top-1/top-2 |
| C — CUDA sin split | pack de 8.9 GB en `runtime_cuda` con `effort0` | **solo cordura estadística**, no exactitud (ver abajo) |

- Los **token ids de las fixtures 304/304 no los encontré publicados** en el repositorio ni en el repo de HF.
  Si Yael tiene acceso a un Mac con Apple Silicon, `lamq generate <split> --json` sobre 6 prompts fijos produce
  las fixtures (verificar que el JSON incluya los ids). Si no, el nivel M queda pendiente y se declara así.
- El nivel C no puede ser exacto: el pack de 8.9 GB no cabe en 6 GB de VRAM, usa otra tabla de embeddings
  (el split usa int8) y otros routers (el split usa Stage-2 salvo en `effort0`). Sirve para detectar errores
  gruesos (acuerdo top-1 alto en `effort0`), no para afirmar paridad.
- En divergencia greedy: si el margen top-1/top-2 en ese paso es < 1e-3 en logits, clasificar como
  “empate numérico”, continuar en modo *teacher-forced* y reportar ambos números. Nunca ocultar una divergencia.

# 8. E/S y la advertencia de WSL2

- **Los archivos del modelo viven en ext4 dentro de WSL2** (p. ej. `~/models/inkling-split/`), **nunca** en
  `/mnt/c/...`: esa ruta pasa por el sistema de archivos 9P/DrvFs, que es lento para lecturas aleatorias.
  `doctor` falla si la ruta del modelo empieza con `/mnt/`.
- Backends de lectura de `ColdStore`, elegidos por `doctor`:
  1. `direct` (Linux/WSL2, ext4): `O_DIRECT` + `pread`, buffers alineados a 16 KiB (múltiplo de 4 KiB), longitud
     redondeada a página. Equivale al `F_NOCACHE` de Swift.
  2. `buffered`: `pread` normal; usa la caché de páginas del SO como nivel T2 gratis cuando hay RAM.
  3. `win_unbuffered` (solo Vía B, Windows nativo): `CreateFileW` con `FILE_FLAG_NO_BUFFERING` vía `ctypes`.
- El VHDX de WSL2 añade una capa de virtualización: el ancho de banda real en ext4 dentro de WSL2 frente a NTFS
  nativo es **por medir** (`doctor --io`).
- Pinned en WSL2: limitado según NVIDIA (§4.2). El anillo es pequeño (~36 MB) y `doctor` prueba una escalera de
  tamaños de `cudaHostAlloc` para saber hasta dónde llega.
- Si se usa el entorno CuPy de Windows nativo (Vía B), seguir la receta ya verificada en `gpu-mcp`: venv en ruta
  ASCII (`C:/gpu`), una sola familia de wheel (`cupy-cuda13x`).

# 9. CLI (estilo tinyCUDA)

```bash
tinyinkling info    MODEL_DIR             # lee split.json y encabezados; imprime las tablas de §3 y §4
tinyinkling doctor  [MODEL_DIR]           # compila Y ejecuta los kernels; mide lo que pueda
tinyinkling bench   MODEL_DIR --json out.json
tinyinkling generate MODEL_DIR -p "¿Cuánto es 17 × 24?" --max-tokens 64 --greedy
tinyinkling parity  MODEL_DIR --fixtures fixtures.json
tinyinkling serve   MODEL_DIR --port 8080          # 127.0.0.1 por defecto
```

`doctor` verifica y reporta: GPU visible, *compute capability* (8.6 esperado), número de SM, VRAM libre
(`cudaMemGetInfo`), driver y CUDA; generación/ancho de enlace PCIe actual y máximo (`nvidia-smi
--query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max`; en WSL
`nvidia-smi` es parcial, consultar desde Windows si falta); RAM total; ruta del modelo (falla en `/mnt/`);
presencia y tamaño de los 90 archivos; SHA-256 contra los hashes LFS de HF (opcional, lento); E/S
aleatoria de 2–4.5 MB sobre los `.bin` fríos; H2D *pinned* vs paginable; escalera de `cudaHostAlloc`;
cada kernel contra su referencia en datos sintéticos. Sin GPU, los chequeos de GPU se **saltan** y lo dicen.

# 10. Servidor OpenAI-compatible para Hermes

- Endpoints: `POST /v1/chat/completions` (con `stream`, `tools`, `reasoning_effort`, `reasoning_content`),
  `GET /v1/models`, `GET /health`. Mismo contrato que `runtime_cuda/server.py` (temperatura y semilla;
  `top_p` fijo en 1; `tool_choice` `auto`/`none`).
- Plantilla de chat: la del repo (`chat_template.jinja`), con `<|content_thinking|>` →
  `reasoning_content` y `<|content_invoke_tool_json|>` → `tool_calls`.
- **Seguridad**: escucha en `127.0.0.1` por defecto. Enlazar a otra dirección **exige**
  `TINYINKLING_API_KEY` (bearer / `x-api-key`), igual que `LAMQ_API_KEY` en `lamq serve`; sin la variable,
  el proceso se niega a arrancar. Sin CORS, cuerpo máximo 1 MiB, un flujo a la vez (*lock*), sin telemetría
  saliente, sin puertos abiertos al exterior.
- Hermes (comandos de la tarjeta del modelo):

```bash
hermes config set model.provider custom
hermes config set model.base_url http://127.0.0.1:8080/v1
hermes config set model.default shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB
```

- Si el servidor corre en WSL2 y Hermes en Windows: el reenvío de `localhost` de WSL2 debería bastar;
  **verificar** en M3. No abrir `0.0.0.0` para resolverlo.
- Opcional: exponer `doctor`/`bench` como herramientas de `gpu-mcp` (MIT, de Yael) para que Hermes pueda
  consultar el estado de la GPU por MCP. No es necesario para servir el modelo.

# 11. Plan de pruebas

| Prueba | Qué fija | Sin CUDA |
|---|---|---|
| `test_manifest` | `split.json` se parsea; 1,059 + 2,013 = 3,072; `off % 16384 == 0`; 7 tamaños de registro | corre |
| `test_safetensors_reader` | encabezados y offsets correctos contra archivos sintéticos | corre |
| `test_cold_record_layout` | `codes+scales` de `gu`+`dn` == `len` para cada frío | corre |
| `test_io_backends` | lectura alineada de un archivo sintético con registros de tamaño irregular, incluido el último (EOF corto) | corre |
| `test_lru` | expulsión por *tick*, *pinning*, admisión de prefill | corre |
| `test_kernels_vs_reference` | nivel K de §7 | **skip** |
| `test_synthetic_model` | nivel S | **skip** |
| `test_residency_invariance` | nivel R, bit a bit | **skip** |
| `test_determinism` | 5 repeticiones + 2 contextos nuevos, idénticos | **skip** |
| `test_memory_ceiling` | pico de VRAM ≤ presupuesto configurado; falla limpio (sin OOM a mitad) si no cabe | **skip** |
| `test_effort0_switch` | el marcador cambia routers y salta L18 | corre (lógica) / skip (GPU) |
| `test_server_framing` | SSE, tool calls, 400/503, rechazo de bind no-loopback sin clave | corre |
| `test_no_network` | el paquete no abre sockets salientes ni lee credenciales (como tinyCUDA) | corre |

Los tests de GPU **se saltan con un motivo** cuando no hay CUDA; nunca pasan en silencio.

`bench` reporta en JSON: tok/s de decodificación, TTFT, tok/s de prefill, **MB fríos/token**, aciertos
`kept/cached/read`, ms de lectura y de H2D por token, fracción solapada, pico de VRAM y de RAM, relojes,
potencia y temperatura (con chequeo de validez de telemetría como `--check-telemetry` de `runtime_cuda`),
y el contrato de §7. Prompts fijos: los 6 tipos de la tabla del iPhone (math/razonamiento con esfuerzo
alto, math/razonamiento/código/prosa con `effort=0`) para comparar en la misma forma.

# 12. Hitos

**M0 — Línea base con llama.cpp en la Victus (sin escribir código del paquete).**
llama.cpp mainline ≥ b12611 con CUDA (el README de Unsloth exige esa versión: antes, las escalas NVFP4
por experto se pierden en las pasadas 2 y 3 del bucle). GGUF de `unsloth/Inkling-2-Mini-GGUF/Mainline_Support/`
(renombrar `.gguf_file` → `.gguf`); elegir el cuant que quepa (**por medir**). Barrer `--n-cpu-moe N`
(o `-ot` sobre los tensores de expertos) con `llama-bench`: pp512, tg128, VRAM, RAM. Registrar los datos del
hardware (RAM, NVMe y su generación, enlace PCIe, TGP, driver). Levantar `llama-server` en 127.0.0.1 y
conectar Hermes: valida la ruta de Hermes antes de tener motor propio.
*Salida:* `RESULTS.md` con números medidos y la configuración exacta.

**M1 — Cargador + paridad en un split sintético diminuto.**
Manifest, lector `safetensors`, `ColdStore` con backends, anillo *pinned*, `ExpertLRU`, `SplitPackedMoE`,
`make_synthetic_split`, `doctor`. Tests de §11 que no necesitan el modelo real, en verde.
*Salida:* niveles K, S, R en verde en la Victus; `doctor` completo.

**M2 — Modelo completo.**
Integración con capas de `runtime_cuda`, `Int8HostEmbed`, L18, router dual, cabeza, prefill agrupado,
`tune` en la 3050. Generación greedy coherente; determinismo y residencia bit a bit; `bench` con números
medidos; techo de memoria verificado; nivel M si hay fixtures.
*Salida:* tabla “Medido — RTX 3050 6GB Laptop” en el README, como en tinyCUDA, y comparación honesta con M0.

**M3 — `serve` + Hermes.**
Endpoints, streaming, tools, razonamiento, autenticación fuera de loopback, prueba de extremo a extremo con
Hermes como *custom endpoint*. Opcional: herramientas en `gpu-mcp`.
*Salida:* una sesión de Hermes con tool calls contra `tinyinkling serve`, registrada.

**M4 (opcional) — Vía B, CuPy puro en Windows nativo.** Puerto de kernels con paridad contra la Vía A.

# 13. Riesgos

| # | Riesgo | Efecto | Mitigación / cómo se sabe |
|-:|------------------|----------------|------------------|
| 1 | **Ancho de banda del NVMe del portátil** (modelo y generación desconocidos) y la capa VHDX de WSL2 | lecturas frías dominan el tiempo por token (11–41 ms/token según §4.4) | `doctor --io`; caché T2 en RAM / caché de páginas; LRU más grande en VRAM; prefetch P1–P3 |
| 2 | **Techo de 6 GB** (lo usable bajo WDDM es menos) | sin margen, el LRU y el contexto se encogen; OOM a mitad | presupuesto explícito al arrancar, fallo limpio antes de cargar, KV `q8_0`, derrame de KV a host |
| 3 | **Afirmaciones del autor no verificadas** (33.8 MB/token, 96.83% de aciertos, 78.78% macro-4, 3.88 GB) | medidas en iPhone/Mac con sus prompts; en otra carga de trabajo pueden ser peores | medir en la Victus; reportar lo nuestro, citar lo suyo como suyo |
| 4 | Enlace PCIe x4/x8 de la GPU del portátil (no verificado) | H2D de 2.8–5.6 ms/token a 33.8 MB | `doctor` lee el enlace; solapamiento con cómputo |
| 5 | **Optimus / estados de energía**: la dGPU duerme, latencia de despertar, límite de potencia (TGP desconocido), térmica | primera petición lenta; tok/s inestable | perfil “alto rendimiento” para `python.exe`, contexto CUDA caliente en `serve`, telemetría en `bench` |
| 6 | 48 sincronizaciones D2H por token (routing) | impide capturar el paso en un CUDA graph como hace `runtime_cuda` | aceptarlo en v1; medir su costo; investigar después |
| 7 | Acoplamiento a APIs internas de `runtime_cuda` (Vía A) | un cambio upstream rompe el adaptador | fijar commit; test de humo en cada actualización |
| 8 | Triton en Windows nativo no oficial | la Vía A exige WSL2 | declarado; Vía B para nativo |
| 9 | Pinned limitado en WSL2 (documentado por NVIDIA) | anillo grande o T2 *pinned* fallan | anillo pequeño; T2 paginable |
| 10 | Discrepancia de KV de la tarjeta (§4.1) | presupuesto de 16K puede no caber como se anuncia | medir; `q8_0` |
| 11 | Sin fixtures Mac publicadas | paridad externa incompleta | declararlo; generar en Mac si hay acceso |
| 12 | Repo del split sin campo de licencia en su metadata de HF | ambigüedad para redistribuir pesos | no redistribuimos pesos (§14) |

**Los tres principales:** (1) ancho de banda del NVMe/WSL2, (2) el techo de 6 GB, (3) cifras del autor sin verificar.

# 14. Licencias y atribución

- `tinyinkling.py`: **MIT** (regla del laboratorio: código MIT, contenido CC BY 4.0).
- Código reutilizado o portado de LookAtMyQuant (`runtime_cuda`, `runtime_mlx`, `runtime_swift`): **MIT,
  © 2026 Shin Megami Boson**. Se conserva el aviso de copyright y permiso en `THIRD_PARTY_NOTICES.md`
  (tinyCUDA ya tiene ese archivo) y en el encabezado de cada bloque portado, con el archivo y commit de origen.
  En la Vía A el código se importa como dependencia, no se copia.
- Modelo base `thinkingmachines/Inkling-2-Mini`: la metadata de HF declara **apache-2.0** (leído en la API de HF).
- El repo del split `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB` **no declara licencia** en su
  metadata (campo ausente en `cardData`). tinyINKLING **no redistribuye pesos**: el usuario los descarga de HF.
- GGUF de Unsloth (línea base M0): metadata **apache-2.0**.
- `gpu-mcp` (opcional): MIT, de Yael.
- **Evidence ≠ Authority**: las cifras de la tarjeta y del README de LookAtMyQuant son del autor; este documento
  las cita como tales y no las hace propias. Supervisar informa; Yael decide.

# 15. Lo que no es (sección honesta, para el README)

- **No es rápido.** En el mejor caso es memoria-limitado por ~2.1 GB/token de lecturas de VRAM más el disco.
  Un pack que cabe entero en VRAM siempre será más rápido; este existe por **calidad que cabe**, no por velocidad.
- **No es general.** Lee un formato, de un modelo, de un autor.
- **Sus números de calidad no son suyos.** Hereda los del split; no corre benchmarks de calidad.
- **Determinista no significa idéntico a MLX.** Significa idéntico a sí mismo, siempre, sin importar dónde
  estaba cada experto. La paridad con otros motores se mide y se reporta, divergencias incluidas.

# 16. Preguntas abiertas para Yael

1. Nombre (§0).
2. Vía A (WSL2, reutiliza `runtime_cuda`) o Vía B (CuPy puro, Windows nativo) para M1–M3 (§6.1).
3. ¿Hay acceso a un Mac con Apple Silicon para generar las fixtures de paridad (§7)?
4. RAM total de la Victus, si ya se conoce (decide el nivel T2).

# Fuentes

- Tarjeta del modelo: https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB
- API / lista de archivos: https://huggingface.co/api/models/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB
- `split.json`, `config.json`, `manifest.json`, `layer_00_meta.json` y encabezados `safetensors`, leídos de
  `https://huggingface.co/shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-3.9-5.6GB/resolve/main/…`
- LookAtMyQuant: https://github.com/ShinMegamiBoson/lookatmyquant (README, LICENSE, `runtime_cuda/README.md`,
  `runtime_cuda/inkling/{formats,gemv,model}.py`, `runtime_cuda/server.py`,
  `runtime_cuda/inkling/tuning/COVERAGE.md`, `runtime_swift/README.md`,
  `runtime_swift/Sources/LookAtMyQuantInkling/InklingSplit.swift`)
- tinyCUDA: https://github.com/MYaelMendez/tinycuda · gpu-mcp: https://github.com/MYaelMendez/gpu-mcp
- Modelo base: https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini
- GGUF: https://huggingface.co/api/models/unsloth/Inkling-2-Mini-GGUF y
  https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Mainline_Support/README.md
- CUDA on WSL User Guide (limitación de memoria *pinned*): https://docs.nvidia.com/cuda/wsl-user-guide/index.html
