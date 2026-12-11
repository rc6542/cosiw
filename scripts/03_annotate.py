"""Judge texts with GPT (OpenAI Batch API) or Gemini (Vertex AI batch) using Qi et al.'s prompt.

GPT:
    python scripts/03_annotate.py gpt prepare --source posts.csv --column both --run-dir RUN
    python scripts/03_annotate.py gpt submit --run-dir RUN
    python scripts/03_annotate.py gpt collect --run-dir RUN [--wait]
    python scripts/03_annotate.py gpt recover --run-dir RUN       # online retry of failed requests
Gemini (reuses the exact prompts of a prepared GPT run):
    python scripts/03_annotate.py gemini prepare --source-run GPT_RUN --run-dir RUN
    python scripts/03_annotate.py gemini submit --run-dir RUN [--project ID --bucket gs://BUCKET]
    python scripts/03_annotate.py gemini collect --run-dir RUN [--wait]
    python scripts/03_annotate.py gemini recover --run-dir RUN    # online retry of failed requests

``--column both`` judges original_ja and grok_translation separately; any other value names one
text column. submit/collect/recover call paid APIs (OPENAI_API_KEY; authenticated gcloud).
recover retries each failed request once with the identical request, at most ``--max-posts``
requests (default: 5% of the run); posts that still have no valid label are left out later.
Paper runs: three GPT runs and one Gemini run per text; see README.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from ragebait import cli, config
from ragebait.llm import openai_batch, vertex_batch
from ragebait.prompts import japanese_prompt

LOGGER = logging.getLogger("annotate")
POLL_SECONDS = 60


def main() -> None:
    parser = cli.base_parser(__doc__.splitlines()[0])
    parser.add_argument("provider", choices=["gpt", "gemini"])
    parser.add_argument("command", choices=["prepare", "submit", "collect", "recover"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="GPT prepare: CSV with the texts")
    parser.add_argument("--column", default="original_ja", help="GPT prepare: text column, or 'both'")
    parser.add_argument("--source-run", type=Path, help="Gemini prepare: prepared GPT run to copy prompts from")
    parser.add_argument("--gpt-model", default=config.GPT_MODEL)
    parser.add_argument("--gemini-model", default=config.GEMINI_MODEL)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--reasoning-effort", default=config.GPT_REASONING_EFFORT, help="GPT only")
    parser.add_argument("--project", default=config.GCP_PROJECT, help="Gemini submit: Google Cloud project ID")
    parser.add_argument("--bucket", default=config.GCS_BUCKET, help="Gemini submit: gs://bucket for batch files")
    parser.add_argument("--location", default="global", help="Gemini submit: Vertex AI location")
    parser.add_argument("--wait", action="store_true", help="collect: poll every minute until the batch ends")
    parser.add_argument(
        "--max-posts", type=int, default=None, help="recover: most failed requests to retry (default: 5%% of the run)"
    )
    args = parser.parse_args()
    cli.setup_logging()

    # gpt: openai batch api
    if args.provider == "gpt":
        if args.command == "prepare":
            if not args.source:
                raise SystemExit("gpt prepare needs --source CSV")
            openai_batch.prepare(
                args.source,
                args.column,
                args.run_dir,
                japanese_prompt(),
                args.gpt_model,
                args.temperature,
                args.reasoning_effort,
            )
        elif args.command == "submit":
            openai_batch.submit(args.run_dir)
        elif args.command == "collect":
            while not openai_batch.collect(args.run_dir) and args.wait:
                time.sleep(POLL_SECONDS)
        else:
            openai_batch.recover(args.run_dir, args.max_posts)
        return

    # gemini: vertex ai batch prediction
    if args.command == "prepare":
        if not args.source_run:
            raise SystemExit("gemini prepare needs --source-run (a prepared GPT run)")
        vertex_batch.prepare(args.source_run, args.run_dir, args.gemini_model)
    elif args.command == "submit":
        vertex_batch.submit(args.run_dir, args.project, args.bucket, args.location)
    elif args.command == "collect":
        while not vertex_batch.collect(args.run_dir) and args.wait:
            time.sleep(POLL_SECONDS)
    else:
        vertex_batch.recover(args.run_dir, args.max_posts)


if __name__ == "__main__":
    main()
