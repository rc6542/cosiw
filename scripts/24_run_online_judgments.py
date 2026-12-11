"""Experiment 2: judge a frozen experiment's texts online, caching every response.

Run once per provider after 22_prepare_phrase_swaps.py or 23_prepare_followups.py. Calls the
paid APIs: GPT needs OPENAI_API_KEY; Gemini needs ``gcloud auth login`` and a GCP project.
"""

from __future__ import annotations

from pathlib import Path

from ragebait import cli, config
from ragebait.llm import online

EXPERIMENTS = {"phrase16": "analysis/translation_phrase_experiment", "followup20": "analysis/week_final"}


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("experiment", choices=sorted(EXPERIMENTS))
    parser.add_argument("--provider", choices=online.PROVIDERS, required=True)
    parser.add_argument("--workers", type=int, default=4, help="parallel requests (1-8)")
    parser.add_argument(
        "--retry-errors", action="store_true", help="retry saved API failures only, keeping the failed responses"
    )
    parser.add_argument("--project", default=config.GCP_PROJECT, help="GCP project for Gemini")
    args = parser.parse_args()
    cli.setup_logging()
    output_root: Path = cli.resolve_output_root(args, {})
    online.run(output_root / EXPERIMENTS[args.experiment], args.provider, args.workers, args.retry_errors, args.project)


if __name__ == "__main__":
    main()
