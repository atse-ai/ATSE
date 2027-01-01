/* Windows:  cl /I include examples\chat.c lib\atse_engine.lib        Linux:  cc -Iinclude examples/chat.c -Llib -latse_engine
 * chat model.atse */
#include <stdio.h>

#include "atse_engine.h"

int main(int argc, char **argv) {
    const char *request = "{\"messages\": [{\"role\": \"user\", \"content\": \"Why is the sky blue?\"}], \"max_tokens\": 500, \"thinking\": false}";
    atse_model *model;
    atse_stream *stream = NULL;
    const char *text;
    int kind = ATSE_E_INVALID;

    if (argc < 2) {
        fputs("which model file?\n", stderr);
        return 2;
    }
    if (atse_load(argv[1], NULL, &model) != ATSE_OK) {
        fprintf(stderr, "%s\n", atse_last_error());
        return 1;
    }
    if (atse_send(model, request, &stream) == ATSE_OK) {
        while ((kind = atse_next(stream, -1, &text)) > ATSE_END) {
            if (kind == ATSE_TEXT) {
                fputs(text, stdout);
                fflush(stdout);
            }
        }
        if (kind == ATSE_END) {
            char *result = atse_result(stream);
            printf("\n%s\n", result);
            atse_free(result);
        }
    }
    if (kind < 0) fprintf(stderr, "%s\n", atse_last_error());
    if (stream) atse_stream_free(stream);
    atse_model_free(model);
    return kind < 0;
}
