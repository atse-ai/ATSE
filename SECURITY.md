# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private reporting instead:
**Security → Report a vulnerability** on https://github.com/atse-ai/ATSE.

Include what you found, how to reproduce it, and the version or commit. We aim to answer within 7 days.

## Scope

- The local model server (`atse-local serve`) and the desktop app's local API listen on 127.0.0.1. The model server
  has no authentication by design; exposing it to a network is not supported.
- Model files (`.atse`, SafeTensors, GGUF) are parsed by the engine: a crafted file that crashes it or reads out of
  bounds is in scope.
