"""Translate the Japanese posts with Google NMT or Translation LLM.

    python scripts/02_translate.py prepare --system nmt     # offline: snapshot + request files
    python scripts/02_translate.py run --system nmt         # paid API; reuses saved responses
                                                            # (rerun to retry rejected requests)
    python scripts/02_translate.py collect --system nmt     # offline: translated_posts.csv

Requires an authenticated Google Cloud CLI and RAGEBAIT_GCP_PROJECT (project ID).
RAGEBAIT_GCP_PROJECT_NUMBER, if set, is also accepted as the model owner in responses.
"""

from __future__ import annotations

from ragebait import cli, config, translate


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("command", choices=["prepare", "run", "collect"])
    parser.add_argument("--system", choices=sorted(config.TRANSLATION_MODELS), default="nmt")
    parser.add_argument("--project", default=config.GCP_PROJECT, help="Google Cloud project ID")
    parser.add_argument("--limit-batches", type=int, default=None, help="send at most this many requests")
    parser.add_argument(
        "--retry-uncertain",
        action="store_true",
        help="resend requests whose earlier outcome is unknown (may bill a request twice)",
    )
    args = parser.parse_args()
    cli.setup_logging()
    if not args.project:
        raise SystemExit("Set RAGEBAIT_GCP_PROJECT or pass --project.")
    system = translate.TranslationSystem(args.system, args.data_root, args.project, config.GCP_PROJECT_NUMBER)
    if args.command == "prepare":
        translate.prepare(system, args.data_root / "annotation_all_aggregate/aggregated_posts.csv")
    elif args.command == "run":
        translate.run(system, args.limit_batches, args.retry_uncertain)
    else:
        translate.collect(system)


if __name__ == "__main__":
    main()
