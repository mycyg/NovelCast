from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
from contextlib import suppress
from pathlib import Path

import uvicorn

from .api import create_app
from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="novelcast")
    subparsers = parser.add_subparsers(dest="command", required=True)
    serve = subparsers.add_parser("serve", help="Run the loopback-only local service")
    serve.add_argument("--data-dir", type=Path)
    serve.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--fake-providers", action="store_true")
    serve.add_argument("--print-token", action="store_true")
    mcp = subparsers.add_parser("mcp", help="Run the stdio MCP bridge")
    mcp.add_argument("--api-url", required=True)
    llm_worker = subparsers.add_parser("worker-llm", help=argparse.SUPPRESS)
    llm_worker.add_argument("--model", required=True)
    llm_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    llm_worker.add_argument("--port", type=int, default=17829)
    embedding_worker = subparsers.add_parser("worker-embedding", help=argparse.SUPPRESS)
    embedding_worker.add_argument("--model", required=True)
    embedding_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    embedding_worker.add_argument("--port", type=int, default=17830)
    audio_worker = subparsers.add_parser("worker-audio", help=argparse.SUPPRESS)
    audio_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    audio_worker.add_argument("--port", type=int, default=17831)
    stable_audio_worker = subparsers.add_parser("worker-stable-audio", help=argparse.SUPPRESS)
    stable_audio_worker.add_argument("--runtime", required=True, type=Path)
    stable_audio_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    stable_audio_worker.add_argument("--port", type=int, default=17833)
    music3_worker = subparsers.add_parser("worker-music3", help=argparse.SUPPRESS)
    music3_worker.add_argument("--model", required=True, type=Path)
    music3_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    music3_worker.add_argument("--port", type=int, default=17832)
    run_music3 = subparsers.add_parser("run-music3", help=argparse.SUPPRESS)
    run_music3.add_argument("--model", required=True, type=Path)
    run_music3.add_argument("--caption", required=True)
    run_music3.add_argument("--lyrics", default="[instrumental]")
    run_music3.add_argument("--duration", required=True, type=float)
    run_music3.add_argument("--steps", default=30, type=int)
    run_music3.add_argument("--seed", default=0, type=int)
    run_music3.add_argument("--output", required=True, type=Path)
    speaker_worker = subparsers.add_parser("worker-speaker", help=argparse.SUPPRESS)
    speaker_worker.add_argument("--model", required=True, type=Path)
    speaker_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    speaker_worker.add_argument("--port", type=int, default=17834)
    enhancement_worker = subparsers.add_parser("worker-enhancement", help=argparse.SUPPRESS)
    enhancement_worker.add_argument("--model", required=True, type=Path)
    enhancement_worker.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1"])
    enhancement_worker.add_argument("--port", type=int, default=17835)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "serve":
        settings = Settings(
            data_dir=args.data_dir or Settings().data_dir,
            host=args.host,
            port=args.port,
            fake_providers=args.fake_providers,
        )
        with suppress(KeyboardInterrupt):
            asyncio.run(_serve(settings, print_token=args.print_token))
    elif args.command == "mcp":
        from .mcp_server import run_mcp

        run_mcp(args.api_url)
    elif args.command == "worker-llm":
        from mlx_lm.server import main as run_mlx_lm

        sys.argv = [
            "mlx_lm.server",
            "--model",
            args.model,
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--max-tokens",
            "8192",
            "--decode-concurrency",
            "1",
            "--prompt-concurrency",
            "1",
            "--chat-template-args",
            '{"enable_thinking": false}',
            "--log-level",
            "WARNING",
        ]
        run_mlx_lm()
    elif args.command == "worker-embedding":
        from .mlx_embedding_server import run_embedding_server

        run_embedding_server(args.model, args.host, args.port)
    elif args.command == "worker-audio":
        from mlx_audio.server import main as run_mlx_audio

        sys.argv = [
            "mlx_audio.server",
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--tts-max-batch-size",
            "1",
        ]
        run_mlx_audio()
    elif args.command == "worker-stable-audio":
        from .stable_audio_worker import run_stable_audio_worker

        run_stable_audio_worker(args.runtime, args.host, args.port)
    elif args.command == "worker-music3":
        from .music3_worker import run_music3_worker

        run_music3_worker(args.model, args.host, args.port)
    elif args.command == "run-music3":
        from .music3_worker import run_music3_generation

        run_music3_generation(
            model=args.model,
            caption=args.caption,
            lyrics=args.lyrics,
            duration=args.duration,
            steps=args.steps,
            seed=args.seed,
            output=args.output,
        )
    elif args.command == "worker-speaker":
        from .speaker_embedding_worker import run_speaker_embedding_worker

        run_speaker_embedding_worker(args.model, args.host, args.port)
    elif args.command == "worker-enhancement":
        from .enhancement_worker import run_enhancement_worker

        run_enhancement_worker(args.model, args.host, args.port)


async def _serve(settings: Settings, *, print_token: bool) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((settings.host, settings.port))
    sock.listen(2048)
    port = int(sock.getsockname()[1])
    handshake = {"event": "ready", "host": settings.host, "port": port, "pid": os.getpid()}
    if print_token:
        handshake["token"] = settings.auth_token
    print(json.dumps(handshake), flush=True)
    config = uvicorn.Config(
        create_app(settings),
        host=settings.host,
        port=port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )
    await uvicorn.Server(config).serve(sockets=[sock])


if __name__ == "__main__":
    main()
