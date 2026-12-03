"""CLI entry point for `python -m simulator`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
from pathlib import Path

from simulator.config import VALID_PROFILES, SimulatorConfig, parse_bool_flag
from simulator.runner import run_simulation


def build_parser(defaults: SimulatorConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m simulator",
        description="Replay Steam games against the FastAPI model API with optional drift.",
    )
    parser.add_argument("--api-url", default=defaults.api_url)
    parser.add_argument("--csv", dest="data_path", type=Path, default=defaults.data_path)
    parser.add_argument("--count", type=int, default=defaults.count, help="0 = continuous loop")
    parser.add_argument(
        "--interval", dest="interval_sec", type=float, default=defaults.interval_sec
    )
    parser.add_argument("--concurrency", type=int, default=defaults.concurrency)
    parser.add_argument("--drift", default="on" if defaults.drift else "off")
    parser.add_argument("--drift-profile", choices=VALID_PROFILES, default=defaults.drift_profile)
    parser.add_argument("--drift-flag-file", type=Path, default=defaults.drift_flag_file)
    parser.add_argument("--control-port", type=int, default=defaults.control_port)
    parser.add_argument("--database-url", default=defaults.database_url)
    parser.add_argument(
        "--label-delay", dest="label_delay_sec", type=float, default=defaults.label_delay_sec
    )
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--no-wait", action="store_true", help="skip startup /health polling")
    parser.add_argument("--dump-payloads", type=Path, default=None)
    return parser


async def _run_with_signals(config: SimulatorConfig, dump_payloads: Path | None) -> dict:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    return await run_simulation(config, stop_event=stop_event, dump_payloads=dump_payloads)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    defaults = SimulatorConfig.from_env()
    args = build_parser(defaults).parse_args(argv)

    config = SimulatorConfig(
        api_url=args.api_url,
        data_path=args.data_path,
        count=args.count,
        interval_sec=args.interval_sec,
        concurrency=args.concurrency,
        drift=parse_bool_flag(args.drift),
        drift_profile=args.drift_profile,
        drift_flag_file=args.drift_flag_file,
        control_port=args.control_port,
        control_host=defaults.control_host,
        database_url=args.database_url,
        ground_truth_table=defaults.ground_truth_table,
        label_delay_sec=args.label_delay_sec,
        seed=args.seed,
        request_timeout_sec=defaults.request_timeout_sec,
        max_retries=defaults.max_retries,
        wait_for_api=not args.no_wait and defaults.wait_for_api,
        health_timeout_sec=defaults.health_timeout_sec,
    )

    summary = asyncio.run(_run_with_signals(config, dump_payloads=args.dump_payloads))
    summary.pop("payloads", None)
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
