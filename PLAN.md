# Plan · tinyINKLING

Todos los tiempos y tamaños son **estimados** hasta medirlos.

## Máquina objetivo · Victus (SOVEREIGN)
HP Victus 15-fa2xxx · i5-13420H · 32 GB DDR4-3200 (31.6 GB usables) · RTX 3050 6 GB Laptop (CC 8.6) · Windows 11.

## M0 · Línea base (Victus)
Actualizado 2026-12-02 (Yael: "lo que sea mejor para mi tiny GPU").
- **Modelo principal:** `AtomicChat/Inkling-2-Mini-Hermes-Agent-LoRA` → `Inkling-2-Mini-Hermes-AD-IQ2_M.gguf` (9.09 GB, Apache-2.0). Inkling 2 Mini estándar con la LoRA de código para Hermes ya horneada (escala 0.5). Es el más chico que trae Hermes y deja ~20 GB de RAM libres para los expertos.
- **Control:** `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`, sin LoRA, para medir cuánto se pierde de calidad con IQ2_M.
- **llama.cpp ≥ v1.1.0** (26 nov 2026): corrige la salida basura con expertos en RAM. En 6 GB hace falta `--no-op-offload`; sin esa opción pide ~7 GB de VRAM.
- Comando de partida (por medir):
  `llama-server -m Inkling-2-Mini-Hermes-AD-IQ2_M.gguf --alias inkling --jinja --host 127.0.0.1 --port 18081 -ngl 99 --cpu-moe --no-op-offload -c 16384 -np 1 --reasoning-effort none --chat-template-kwargs '{"reasoning_effort":"none"}' --temp 0.4 --top-p 1`
  El contexto empieza en 16K, no en los 65K de la ficha. Después se barre `--n-cpu-moe N` para subir expertos a la GPU mientras quepan.
- Hermes: proveedor OpenAI-compatible, `http://127.0.0.1:18081/v1`, modelo `inkling`.
- Medir: tok/s de prefill y de decode, VRAM, RAM, a 4K y 16K, para IQ2_M y para IQ4_NL.
- Lo que dicen los autores (no lo hemos medido): en tareas de SWE-bench resueltas por ambos, 33.9% menos tokens y 17.2% menos tiempo. Los casos resueltos subieron con una semilla y bajaron con la otra, y la muestra es de 12 tareas.
- Resultado esperado: el número que tinyINKLING tiene que superar.

## Kaggle · laboratorio de medición (T4 x2, cuota gratis)
1. **Mapa de expertos en español:** `kaggle/paso1-mapa-expertos.ipynb`. Sale `hot_experts.csv` y la curva de caché: qué % de selecciones cubren 0.5 / 1 / 1.5 / 2 GB de expertos en VRAM.
2. **imatrix en español:** GGUF propio IQ4/IQ3 calibrado con texto del Instituto.
3. **2 vs 3 pasadas:** `TML-d24-varloop-research` con 2 pasadas contra Inkling normal en un examen corto en español.

Notebooks privados; resultados en un dataset privado de Kaggle.

## Servidor local
- `llama serve` (OpenAI-compatible) en 127.0.0.1, expuesto solo por el túnel del droplet.
- Cada respuesta firma un recibo `ae.receipt` (SHA-256 de prompt, modelo, revisión y salida).
- Hermes → servidor local. Luego Asimov y HANS.

## Runtime tinyINKLING (condicional)
- Caché de expertos en VRAM (estimado ~340 de 3,072 expertos en 1.5 GB) + resto en RAM *pinned*.
- Se construye solo si la curva de Kaggle muestra concentración suficiente y el prototipo supera a M0.
- Diseño en `docs/SPEC.md`.

## Ya resuelto por otros (no lo duplicamos)
- Drafter especulativo: Inkling trae DSpark.
- Prefetch por anticipo del router: Transformers PR #50717 (streaming de expertos).
