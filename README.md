# tinyINKLING

![tinyINKLING · Mission: #hermesLoRA](docs/cover.png)

**Mission: #hermesLoRA** · Hermes con LoRA de código, local en 127.0.0.1.

**Inkling-2-Mini en una laptop RTX de 6 GB.** Un experimento del laboratorio del Instituto Luterano Latinoamericano · #opensourceware.

> Estado: **experimento, nada medido todavía.** Todo número aquí es estimado hasta que corra en la Victus (RTX 3050 6 GB Laptop, i5-13420H, 32 GB RAM).
> Evidence ≠ Authority: las mediciones informan, Yæl decide.

## La idea

Inkling-2-Mini (Thinking Machines Lab) es un MoE de ~26B parámetros físicos y ~3B activos por token (blog de Hugging Face, 20 nov 2026). Es el primer modelo moderno cuyo trabajo por token cabe en una GPU pequeña: lo pesado son los expertos, y de 128 por capa solo se usan 8.

tinyINKLING busca exprimir la 3050 con una **caché de expertos en VRAM**: guardar ahí los expertos que más usa el español del Instituto y traer el resto desde la RAM. llama.cpp mueve expertos por capa entera; elegir expertos sueltos es lo nuevo.

## Plan

Ver [`PLAN.md`](PLAN.md). En corto:

1. **M0 · línea base:** llama.cpp ≥ v1.1.0 + `Inkling-2-Mini-Hermes-AD-IQ2_M.gguf` (9.09 GB, con la LoRA de Hermes) en la Victus, `--cpu-moe --no-op-offload`, con IQ4_NL de control. Medir tok/s.
2. **Kaggle · medición:** mapa de expertos en español ([`kaggle/`](kaggle/)), calibración imatrix, 2 vs 3 pasadas del lazo.
3. **Servidor local:** OpenAI-compatible en 127.0.0.1, detrás del túnel, con un recibo SHA-256 por respuesta.
4. **Runtime tinyINKLING:** solo si le gana con números a la línea base.

## Qué hay aquí

| Ruta | Qué es |
|---|---|
| `docs/SPEC.md` | Especificación técnica (borrador v0.1) del runtime |
| `PLAN.md` | Hitos, mediciones y reglas |
| `kaggle/paso1-mapa-expertos.ipynb` | Notebook de Kaggle (T4 x2): qué expertos elige el router en español. **Sin probar.** |
| `kaggle/moe_trace.cpp` | Herramienta para llama.cpp que registra las elecciones del router |

## Reglas

- $0: solo cómputo propio y la cuota gratis de Kaggle.
- No redistribuimos pesos. Cada quien baja el modelo de su fuente (base Apache-2.0).
- Para alumnos: material libre, nada que vender.
- Código MIT · documentación CC BY 4.0.

## Familia tiny

tiny-voca · tinyGPU · tinyCUDA · tinyPython → tinyASIMOV · **tinyINKLING**

---

*English:* tinyINKLING is an Institute lab experiment to run Inkling-2-Mini (MoE, ~3B active) on a 6 GB RTX 3050 laptop with a per-expert VRAM cache, measured first against llama.cpp `--cpu-moe`. Nothing is benchmarked yet. MIT code, CC BY 4.0 docs, no weights redistributed.
