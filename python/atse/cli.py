"""`atse` command-line interface."""
from __future__ import annotations

import argparse
import json
import sys


def _cmd_info(args: argparse.Namespace) -> int:
    import atse

    m = atse.load(args.file)
    print(m.info())
    if args.tensors:
        for name in m.keys():
            ti = m.tensor_info(name)
            print(f"  {name:<56} {ti['dtype']:<8} {str(ti['shape']):<22} {ti['encoding']:<10} "
                  f"{ti['stored_size']:>12} B  {ti['num_blocks']} blk")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    import atse

    rep = atse.load(args.file).verify(raise_on_error=False)
    print(json.dumps(rep, indent=2))
    return 0 if rep["ok"] else 1


def _cmd_bench(args: argparse.Namespace) -> int:
    import atse

    print(json.dumps(atse.load(args.file).benchmark(), indent=2))
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    import atse

    src = args.src
    if args.hf:
        from .hf import resolve_model_dir
        src = resolve_model_dir(src)
    if args.chat_profile:
        import os
        import tempfile

        from .chat import QWEN3_PROFILE, write_profile_dir

        if not os.path.isdir(src):
            raise SystemExit("--chat-profile needs a model directory as src")
        prof = QWEN3_PROFILE if args.chat_profile == "qwen3" else args.chat_profile
        src = write_profile_dir(src, prof, tempfile.mkdtemp(prefix="atse_chat_", dir=os.path.dirname(os.path.abspath(args.dst))))
    try:
        rep = atse.convert(src, args.dst, block_size=args.block_size << 20,
                           max_shard_bytes=(args.max_shard_mib << 20) if args.max_shard_mib else None,
                           codec=args.codec, quant=args.quant)
    finally:
        if args.chat_profile:
            import shutil

            shutil.rmtree(src, ignore_errors=True)
    print(f"converted {rep['tensors']} tensors ({rep['tensor_bytes'] / 2**20:,.1f} MiB) "
          f"from {len(rep['source_files'])} file(s) in {rep['seconds']:.2f} s -> {rep['output']}")
    if rep["aux_files"]:
        print(f"embedded files: {', '.join(rep['aux_files'])}")
    if rep["skipped_files"]:
        print(f"NOT embedded  : {', '.join(rep['skipped_files'])}")
    print(f"stored tensor bytes: {rep['stored_bytes'] / 2**20:,.1f} MiB "
          f"(x{rep['tensor_bytes'] / max(rep['stored_bytes'], 1):.3f} vs source)")
    if rep["quantized"]:
        worst = max(rep["quantized"], key=lambda q: q["rel_l2"])
        mean = sum(q["rel_l2"] for q in rep["quantized"]) / len(rep["quantized"])
        print(f"quantized {len(rep['quantized'])} tensors (LOSSY): mean rel. L2 error {mean:.4f}, "
              f"worst {worst['rel_l2']:.4f} ({worst['name']})")
    for name, why in rep["quant_skipped"]:
        print(f"kept dense: {name}: {why}")
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    from .chat import Chat

    for stream in (sys.stdout, sys.stderr):  # e.g. a cp1252 Windows console: never fail on model output
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    chat = Chat(args.model, context=args.context, thinking={"on": True, "off": False}.get(args.thinking),
                effort=args.effort, system=args.system, kv=args.kv, device=args.device, seed=args.seed,
                speculative=args.speculative or None)
    u = chat.usage()
    print(f"[context {u['context']} tokens, kv {u['kv']} {u['kv_bytes'] / 2**20:,.0f} MiB, rope "
          f"{u['rope_scaling'] or 'native'}; thinking {'on' if chat.thinking else 'off'}, effort {chat.effort}]")
    print("[commands: /think /nothink /effort low|medium|high /reset /undo /usage /quit]")
    levels = list(chat.profile["effort"]["levels"])
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line[1:].partition(" ")
            if cmd in ("quit", "exit", "q"):
                return 0
            elif cmd == "think":
                chat.thinking = True
            elif cmd == "nothink":
                chat.thinking = False
            elif cmd == "effort" and arg in levels:
                chat.effort = arg
            elif cmd == "reset":
                chat.reset()
            elif cmd == "undo":
                chat.undo()
            elif cmd == "usage":
                print(json.dumps(chat.usage(), indent=1))
                continue
            else:
                print(f"? effort levels: {', '.join(levels)}")
                continue
            print(f"[thinking {'on' if chat.thinking else 'off'}, effort {chat.effort}, {len(chat.messages)} messages]")
            continue
        shown = {"kind": None}

        def on_text(kind: str, text: str) -> None:
            if kind != shown["kind"]:
                if kind == "reasoning":
                    print("[2m", end="")
                elif shown["kind"] == "reasoning":
                    print("[0m", end="")
                shown["kind"] = kind
            if not args.hide_reasoning or kind == "answer":
                print(text, end="", flush=True)

        r = chat.send(line, on_text=on_text)
        print("[0m")
        st = r.stats
        print(f"[{st['generated_tokens']} tokens ({st['think_tokens']} thinking{', budget hit' if st['think_forced'] else ''})"
              f", {st['decode_tokens_per_s']:.0f} tok/s, prompt {st['prompt_tokens']} new + {st['reused_tokens']} "
              f"reused, ttft {st['time_to_first_token_s'] * 1000:.0f} ms]")


def _cmd_export(args: argparse.Namespace) -> int:
    import atse

    for p in atse.export_safetensors(args.src, args.out_dir):
        print(p)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from atse.runtime import Generator

    g = Generator(args.model, backend=args.backend, max_tokens=args.max_tokens)
    text, stats = g.generate(args.prompt, max_new_tokens=args.max_new, temperature=args.temperature, top_k=args.top_k,
                             seed=args.seed)
    print(text)
    print(json.dumps({"backend": type(g.engine).__name__, **stats}), file=sys.stderr)
    return 0


def _cmd_quantize(args: argparse.Namespace) -> int:
    from atse.quantize_model import quantize

    meta = quantize(args.src, args.dst, bits=args.bits, dim=args.dim, group=args.group, calib_seqs=args.calib_seqs,
                    calib_len=args.calib_len, quantize_head=args.quantize_head, method=args.method)
    print(json.dumps({k: v for k, v in meta.items() if k != "tensors"}, indent=1))
    return 0


def _cmd_gguf_export(args: argparse.Namespace) -> int:
    from atse.gguf_io import export_gguf

    rep = export_gguf(args.src, args.dst, arch=args.arch, lossy_fallback=args.lossy_fallback)
    print(f"exact: {len(rep['exact'])} tensors, lossy fallback: {len(rep['fallback'])}")
    return 0


def _cmd_gguf_import(args: argparse.Namespace) -> int:
    from atse.gguf_io import import_gguf

    rep = import_gguf(args.src, args.dst)
    print(f"exact: {len(rep['exact'])} tensors, dequantized: {len(rep['dequantized'])}")
    for name, kind in rep["dequantized"]:
        print(f"  dequantized {name} ({kind})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="atse", description="Adaptive Tensor Storage & Execution")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="summarize an .atse file")
    s.add_argument("file")
    s.add_argument("--tensors", action="store_true", help="list every tensor")
    s.set_defaults(fn=_cmd_info)

    s = sub.add_parser("verify", help="check every block hash")
    s.add_argument("file")
    s.set_defaults(fn=_cmd_verify)

    s = sub.add_parser("convert", help="SafeTensors file / HF model directory -> ATSE")
    s.add_argument("src", help="file, model directory, or (with --hf) a Hugging Face repo id")
    s.add_argument("dst", help="output .atse path")
    s.add_argument("--hf", action="store_true", help="treat src as a repo id in the local HF cache")
    s.add_argument("--block-size", type=int, default=16, help="block size in MiB (default 16)")
    s.add_argument("--max-shard-mib", type=int, default=0, help="split output into shards of this size")
    s.add_argument("--codec", default="raw", choices=["raw", "zstd", "lz4", "shuffle-zstd", "auto", "exp-rans", "auto-exact"],
                   help="lossless block codec (default raw = zero-copy reads)")
    s.add_argument("--quant", default=None, help="LOSSY weight quantization, e.g. int8, int4, int4-g64")
    s.add_argument("--chat-profile", default=None,
                   help="embed a chat profile (atse_chat.json: thinking, effort levels, context): a JSON file, or "
                        "'qwen3' for the built-in Qwen3 hybrid-thinking profile")
    s.set_defaults(fn=_cmd_convert)

    s = sub.add_parser("chat", help="interactive chat (context size, thinking mode, effort levels)")
    s.add_argument("model")
    s.add_argument("--context", type=int, default=None, help="KV capacity in tokens (YaRN past the native window)")
    s.add_argument("--thinking", choices=["on", "off"], default=None)
    s.add_argument("--effort", default=None, help="effort level (profile levels; default low|medium|high)")
    s.add_argument("--system", default=None, help="system prompt")
    s.add_argument("--kv", choices=["auto", "f16", "kvc8", "int8"], default="auto",
                   help="KV cache: auto (default: 8-bit per-channel-K cache from 4K context, f16 below), f16, kvc8, int8 (older, experimental)")
    s.add_argument("--device", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--speculative", type=int, default=4, metavar="K",
                   help="speculative decoding with n-gram drafts, up to K (1-7) per step (default 4; 0 = off); same output distribution")
    s.add_argument("--hide-reasoning", action="store_true")
    s.set_defaults(fn=_cmd_chat)

    s = sub.add_parser("export", help="ATSE -> SafeTensors (+ embedded config/tokenizer files)")
    s.add_argument("src")
    s.add_argument("out_dir")
    s.set_defaults(fn=_cmd_export)

    s = sub.add_parser("generate", help="generate text (native CUDA engine, CPU fallback)")
    s.add_argument("model")
    s.add_argument("prompt")
    s.add_argument("--max-new", type=int, default=64)
    s.add_argument("--max-tokens", type=int, default=4096)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--top-k", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--backend", default="auto", choices=["auto", "cuda", "cpu"])
    s.set_defaults(fn=_cmd_generate)

    s = sub.add_parser("quantize", help="GPTQ-VQ / GPTQ-INT4 quantization of a HF model to ATSE (LOSSY)")
    s.add_argument("src", help="HF model directory or repo id in the local cache")
    s.add_argument("dst")
    s.add_argument("--method", default="gptq-vq", choices=["gptq-vq", "gptq-int4"])
    s.add_argument("--bits", type=int, default=2, help="VQ bits per dimension")
    s.add_argument("--dim", type=int, default=4)
    s.add_argument("--group", type=int, default=128)
    s.add_argument("--calib-seqs", type=int, default=128)
    s.add_argument("--calib-len", type=int, default=512)
    s.add_argument("--quantize-head", action="store_true", help="also quantize an untied output head")
    s.set_defaults(fn=_cmd_quantize)

    s = sub.add_parser("gguf-export", help="ATSE -> GGUF (exact for dense, Q8_0, Q4_0)")
    s.add_argument("src")
    s.add_argument("dst")
    s.add_argument("--arch", default="atse")
    s.add_argument("--lossy-fallback", default=None, choices=[None, "f16", "f32"])
    s.set_defaults(fn=_cmd_gguf_export)

    s = sub.add_parser("gguf-import", help="GGUF -> ATSE")
    s.add_argument("src")
    s.add_argument("dst")
    s.set_defaults(fn=_cmd_gguf_import)

    s = sub.add_parser("bench", help="storage micro-benchmark on this machine")
    s.add_argument("file")
    s.set_defaults(fn=_cmd_bench)
    return p


# `atse-local` commands also answer to `atse` (one name for users): models, downloads, chat, API, app
LOCAL_COMMANDS = ("doctor", "models", "pull", "list", "rm", "run", "serve", "app", "shell", "config",
                  "move-models")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] in (["-h"], ["--help"]):
        # the app's commands first (what most users want), then the converter / developer commands
        try:
            from atse_local.cli import build_parser as local_parser
        except ImportError:
            pass
        else:
            local_parser().print_help()
            print("\nconverter and developer commands: atse {info,verify,convert,chat,export,generate,quantize,"
                  "gguf-export,gguf-import,bench} (atse <command> --help)")
            return 0
    if not argv or argv[0] in LOCAL_COMMANDS:
        try:
            from atse_local.cli import main as local_main
        except ImportError:
            if argv:
                raise
        else:
            return local_main(argv)
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
