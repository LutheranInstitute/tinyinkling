// moe_trace: registra qué expertos elige el router de un MoE en llama.cpp.
// Basado en la estructura de examples/eval-callback. MIT. SIN PROBAR: la API de llama.cpp cambia; ajustar si no compila.
// Uso: llama-moe-trace -m model.gguf -f prompts.txt -ngl 99 [--split-mode layer] > counts.csv
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct trace_state {
    std::map<std::pair<int,int>, long long> counts; // (visita/capa, experto) -> veces
    std::vector<int32_t> buf;
    long long tokens = 0;
};

static bool cb(struct ggml_tensor * t, bool ask, void * ud) {
    const char * name = ggml_get_name(t);
    const bool want = strncmp(name, "ffn_moe_topk", 12) == 0 && t->type == GGML_TYPE_I32;
    if (ask) return want;
    if (!want) return true;
    auto * st = (trace_state *) ud;
    int layer = -1;
    const char * dash = strrchr(name, '-');
    if (dash) layer = atoi(dash + 1);
    const int64_t n = ggml_nelements(t);
    st->buf.resize(n);
    ggml_backend_tensor_get(t, st->buf.data(), 0, n * sizeof(int32_t));
    for (int64_t i = 0; i < n; i++) st->counts[{layer, st->buf[i]}]++;
    return true;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    trace_state st;
    params.cb_eval = cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    common_init_result init = common_init_from_params(params);
    llama_model   * model = init.model.get();
    llama_context * ctx   = init.context.get();
    if (!model || !ctx) { fprintf(stderr, "no se pudo cargar el modelo\n"); return 1; }

    // prompts: un bloque por línea en el archivo -f (params.prompt trae el contenido)
    std::vector<std::string> prompts;
    { std::string cur; for (char c : params.prompt) { if (c == '\n') { if (!cur.empty()) prompts.push_back(cur); cur.clear(); } else cur += c; } if (!cur.empty()) prompts.push_back(cur); }

    const int n_ctx = llama_n_ctx(ctx);
    int done = 0;
    for (auto & p : prompts) {
        std::vector<llama_token> toks = common_tokenize(ctx, p, true);
        if ((int) toks.size() > n_ctx) toks.resize(n_ctx);
        llama_memory_clear(llama_get_memory(ctx), true);
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), toks.size()))) { fprintf(stderr, "decode falló en prompt %d\n", done); continue; }
        st.tokens += toks.size();
        if (++done % 25 == 0) fprintf(stderr, "%d/%zu prompts, %lld tokens\n", done, prompts.size(), st.tokens);
    }
    printf("layer,expert,count\n");
    for (auto & kv : st.counts) printf("%d,%d,%lld\n", kv.first.first, kv.first.second, kv.second);
    fprintf(stderr, "listo: %d prompts, %lld tokens\n", done, st.tokens);
    llama_backend_free();
    return 0;
}
