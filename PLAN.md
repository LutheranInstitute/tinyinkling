# Plan · tinyINKLING

Todos los tiempos y tamaños son **estimados** hasta medirlos.

## Máquina objetivo · Victus (SOVEREIGN)
HP Victus 15-fa2xxx · i5-13420H · 32 GB DDR4-3200 (31.6 GB usables) · RTX 3050 6 GB Laptop (CC 8.6) · Windows 11.

## M0 · Línea base (Victus)
- llama.cpp con `ggml-org/Inkling-2-Mini-GGUF:IQ4_NL`, expertos en CPU (`--cpu-moe` / `--n-cpu-moe N`), atención en la GPU.
- Medir: tok/s de prefill y de decode, VRAM, RAM, a 4K y 16K de contexto.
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
