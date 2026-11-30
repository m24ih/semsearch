#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static void log_to_stderr(enum ggml_log_level /*level*/, const char * text, void * /*user_data*/) {
    if (text) {
        std::fputs(text, stderr);
    }
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Minimal JSON string field extractor for single-line JSON requests.
static bool extract_json_string(const std::string & line, const std::string & key, std::string & out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = line.find(needle);
    if (pos == std::string::npos) return false;
    pos = line.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    pos++;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) pos++;
    if (pos >= line.size() || line[pos] != '"') return false;
    pos++;
    out.clear();
    while (pos < line.size()) {
        char c = line[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < line.size()) {
            char esc = line[pos++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= line.size()) {
                        unsigned int code = 0;
                        std::sscanf(line.substr(pos, 4).c_str(), "%x", &code);
                        pos += 4;
                        if (code < 0x80) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (code >> 6)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (code >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
                        }
                    }
                    break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static std::vector<float> l2_normalize(const float * data, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = static_cast<double>(data[i]);
        sum += v * v;
    }
    float scale = (sum > 0.0) ? static_cast<float>(1.0 / std::sqrt(sum)) : 0.0f;
    std::vector<float> out(n);
    for (int i = 0; i < n; ++i) {
        out[i] = data[i] * scale;
    }
    return out;
}

static void emit_vec(int dim, const std::vector<float> & vec) {
    std::ostringstream oss;
    oss << "{\"ok\":true,\"dim\":" << dim << ",\"vec\":[";
    for (int i = 0; i < dim; ++i) {
        if (i > 0) oss << ',';
        oss << vec[i];
    }
    oss << "]}\n";
    std::cout << oss.str() << std::flush;
}

static void emit_err(const std::string & msg) {
    std::cout << "{\"ok\":false,\"error\":\"" << json_escape(msg) << "\"}\n" << std::flush;
}

struct WorkerState {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    mtmd_context * mtmd = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    int embd_size = 768;
    int row_size = 0;
    int max_tokens = 512;

    ~WorkerState() {
        if (batch) llama_batch_ext_free(batch);
        if (mtmd) mtmd_free(mtmd);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }

    bool add_token(llama_token tok, llama_pos & pos) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0) return false;
        llama_pos p[4] = {pos, 0, 0, 0};
        if (!llama_batch_ext_set_pos(batch, idx, p) || !llama_batch_ext_set_output_embd(batch, idx, true)) {
            return false;
        }
        pos += 1;
        return true;
    }

    bool add_embd_row(const float * row, llama_pos & pos) {
        llama_embd e{row, 1, static_cast<size_t>(row_size)};
        int32_t idx = llama_batch_ext_add_embd(batch, 0, e);
        if (idx < 0) return false;
        llama_pos p[4] = {pos, 0, 0, 0};
        if (!llama_batch_ext_set_pos(batch, idx, p) || !llama_batch_ext_set_output_embd(batch, idx, true)) {
            return false;
        }
        pos += 1;
        return true;
    }

    bool encode_and_emit() {
        int32_t st = llama_process(ctx, LLAMA_PROCESS_TYPE_ENCODE, batch);
        if (st != 0) {
            llama_batch_ext_clear(batch);
            emit_err("llama_process failed with code " + std::to_string(st));
            return false;
        }
        const float * pooled = llama_get_embeddings_seq(ctx, 0);
        if (!pooled) {
            llama_batch_ext_clear(batch);
            emit_err("llama_get_embeddings_seq returned null");
            return false;
        }
        auto vec = l2_normalize(pooled, embd_size);
        llama_batch_ext_clear(batch);
        emit_vec(embd_size, vec);
        return true;
    }

    void handle_text(const std::string & input) {
        llama_batch_ext_clear(batch);
        std::vector<llama_token> tokens(input.size() + 16);
        int32_t n = llama_tokenize(vocab, input.c_str(), static_cast<int32_t>(input.size()),
                                   tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        if (n < 0) {
            tokens.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, input.c_str(), static_cast<int32_t>(input.size()),
                               tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
        }
        if (n <= 0) {
            emit_err("llama_tokenize produced 0 tokens");
            return;
        }
        tokens.resize(static_cast<size_t>(n));
        if (static_cast<int>(tokens.size()) > max_tokens) {
            tokens.resize(static_cast<size_t>(max_tokens - 1));
            tokens.push_back(llama_vocab_eos(vocab));
        }
        llama_pos pos = 0;
        for (llama_token tok : tokens) {
            if (!add_token(tok, pos)) {
                llama_batch_ext_clear(batch);
                emit_err("failed to add token to batch");
                return;
            }
        }
        encode_and_emit();
    }

    void handle_media(const std::string & path, bool expect_audio) {
        if (!mtmd) {
            emit_err("worker started in --text-only mode");
            return;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_file(mtmd, path.c_str(), false, mtmd_helper_init_opt_default());
        if (wrapper.video_ctx) {
            if (wrapper.bitmap) mtmd_bitmap_free(wrapper.bitmap);
            mtmd_helper_video_free(wrapper.video_ctx);
            emit_err("video files must be pre-extracted to frames and wav audio");
            return;
        }
        mtmd_bitmap * bitmap = wrapper.bitmap;
        if (!bitmap) {
            emit_err("failed to load media file: " + path);
            return;
        }
        bool is_audio = mtmd_bitmap_is_audio(bitmap);
        if (is_audio != expect_audio) {
            mtmd_bitmap_free(bitmap);
            emit_err(expect_audio ? "file is not audio" : "file is not an image");
            return;
        }

        if (expect_audio) {
            size_t samples = mtmd_bitmap_get_n_bytes(bitmap) / sizeof(float);
            size_t limit = static_cast<size_t>(30) * static_cast<size_t>(mtmd_get_audio_sample_rate(mtmd));
            if (samples > limit) {
                const float * pcm = reinterpret_cast<const float *>(mtmd_bitmap_get_data(bitmap));
                mtmd_bitmap * clipped = mtmd_bitmap_init_from_audio(limit, pcm);
                mtmd_bitmap_free(bitmap);
                bitmap = clipped;
                if (!bitmap) {
                    emit_err("failed to clip audio to 30s");
                    return;
                }
            }
        }

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const char * marker = mtmd_default_marker();
        mtmd_input_text inp{marker, std::strlen(marker), true, true};
        const mtmd_bitmap * bitmaps[1] = {bitmap};
        int32_t tok_st = mtmd_tokenize(mtmd, chunks, &inp, bitmaps, 1);
        mtmd_bitmap_free(bitmap);

        if (tok_st != 0) {
            mtmd_input_chunks_free(chunks);
            emit_err("mtmd_tokenize failed with code " + std::to_string(tok_st));
            return;
        }

        llama_batch_ext_clear(batch);
        llama_pos pos = 0;
        size_t n_chunks = mtmd_input_chunks_size(chunks);
        for (size_t i = 0; i < n_chunks; ++i) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                size_t count = 0;
                const llama_token * toks = mtmd_input_chunk_get_tokens_text(chunk, &count);
                if (!toks) continue;
                for (size_t k = 0; k < count; ++k) {
                    if (!add_token(toks[k], pos)) {
                        mtmd_input_chunks_free(chunks);
                        llama_batch_ext_clear(batch);
                        emit_err("failed to add chunk text token");
                        return;
                    }
                }
            } else {
                if (mtmd_encode_chunk(mtmd, chunk) != 0) {
                    mtmd_input_chunks_free(chunks);
                    llama_batch_ext_clear(batch);
                    emit_err("mtmd_encode_chunk failed");
                    return;
                }
                const float * rows = mtmd_get_output_embd(mtmd);
                if (!rows) {
                    mtmd_input_chunks_free(chunks);
                    llama_batch_ext_clear(batch);
                    emit_err("mtmd_get_output_embd returned null");
                    return;
                }
                size_t n_tok = mtmd_input_chunk_get_n_tokens(chunk);
                for (size_t r = 0; r < n_tok; ++r) {
                    if (!add_embd_row(rows + r * static_cast<size_t>(row_size), pos)) {
                        mtmd_input_chunks_free(chunks);
                        llama_batch_ext_clear(batch);
                        emit_err("failed to add media embedding row");
                        return;
                    }
                }
            }
        }
        mtmd_input_chunks_free(chunks);
        encode_and_emit();
    }
};

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mmproj_path;
    bool text_only = false;
    bool cpu_only = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (arg == "--mmproj" && i + 1 < argc) {
            mmproj_path = argv[++i];
        } else if (arg == "--text-only") {
            text_only = true;
        } else if (arg == "--cpu") {
            cpu_only = true;
        }
    }

    if (model_path.empty()) {
        std::cerr << "Usage: semsearch-worker --model <path> [--mmproj <path>] [--text-only] [--cpu]\n";
        return 2;
    }

    llama_log_set(log_to_stderr, nullptr);
    mtmd_helper_log_set(log_to_stderr, nullptr);
    ggml_backend_load_all();
    llama_backend_init();

    WorkerState w;
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cpu_only ? 0 : 999;
    w.model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!w.model) {
        std::cout << "{\"ready\":false,\"error\":\"failed to load model\"}\n" << std::flush;
        return 1;
    }

    w.max_tokens = text_only ? 512 : 2048;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(w.max_tokens);
    cparams.n_batch = static_cast<uint32_t>(w.max_tokens);
    cparams.n_ubatch = static_cast<uint32_t>(w.max_tokens);
    cparams.n_seq_max = 1;
    cparams.kv_unified = true;
    cparams.embeddings = true;
    cparams.pooling_type = LLAMA_POOLING_TYPE_MEAN;

    w.ctx = llama_init_from_model(w.model, cparams);
    if (!w.ctx) {
        std::cout << "{\"ready\":false,\"error\":\"failed to create llama context\"}\n" << std::flush;
        return 1;
    }

    if (!text_only && !mmproj_path.empty()) {
        mtmd_context_params mtparams = mtmd_context_params_default();
        mtparams.use_gpu = !cpu_only;
        mtparams.print_timings = false;
        mtparams.warmup = true;
        mtparams.image_min_tokens = 1;
        mtparams.image_max_tokens = 1120;
        w.mtmd = mtmd_init_from_file(mmproj_path.c_str(), w.model, mtparams);
        if (!w.mtmd) {
            std::cout << "{\"ready\":false,\"error\":\"failed to load mmproj\"}\n" << std::flush;
            return 1;
        }
    }

    w.batch = llama_batch_ext_init(w.ctx);
    w.vocab = llama_model_get_vocab(w.model);
    w.embd_size = llama_model_n_embd_out(w.model);
    w.row_size = llama_model_n_embd_inp(w.model);

    std::cout << "{\"ready\":true,\"dim\":" << w.embd_size
              << ",\"text_only\":" << (text_only ? "true" : "false") << "}\n" << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string op;
        if (!extract_json_string(line, "op", op)) {
            emit_err("missing op");
            continue;
        }
        if (op == "quit") {
            std::cout << "{\"ok\":true}\n" << std::flush;
            break;
        } else if (op == "text") {
            std::string input;
            if (!extract_json_string(line, "input", input)) {
                emit_err("missing input");
                continue;
            }
            w.handle_text(input);
        } else if (op == "image") {
            std::string path;
            if (!extract_json_string(line, "path", path)) {
                emit_err("missing path");
                continue;
            }
            w.handle_media(path, false);
        } else if (op == "audio") {
            std::string path;
            if (!extract_json_string(line, "path", path)) {
                emit_err("missing path");
                continue;
            }
            w.handle_media(path, true);
        } else {
            emit_err("unknown op: " + op);
        }
    }

    return 0;
}
