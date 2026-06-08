# EvoMemEval

EvoMemEval is a toolkit for building and evaluating agent memory utility. It
contains scripts to: (1) generate memory records from agent interaction
trajectories, (2) convert memory records into evaluation payloads (point-wise
and pair-wise), and (3) evaluate memory utility using large-model judges.

This README documents repository layout, quickstart commands for smoke tests,
sample data usage, and recommendations for preparing the project for public
release. The examples use the repository scripts as provided; external dataset
and model dependencies are not included in this repo.

Contributors
------------
Yishuo Cai, Xingyu Guo

Repository layout (key files)
----------------------------

code/EvoMemEval/
- build/
	- build_original_data.py     # Generate memory_records from raw data
	- convert_point_pair.py      # Convert memory_records -> point-wise / pair-wise payloads
- evaluate/
	- eval_point_pair_wise.py    # Evaluation runner (point / pair)
	- data/                      # Example payloads and small samples for smoke-tests
- scripts/
	- setup.sh                   # Create virtualenv and install dependencies
- requirements.txt
- .env.sample
- LICENSE

Quick start (smoke test)
------------------------

1. Clone and prepare the environment:

```bash
git clone <your-repo-url>
cd code/EvoMemEval
./scripts/setup.sh
source .venv/bin/activate
```

2. Run a minimal conversion and dry-run evaluation (no external API calls):

```bash
# convert example memory to point/pair
python build/convert_point_pair.py \
	--input evaluate/data/sample_memory_records.jsonl \
	--output-dir evaluate/data \
	--dataset-name sample --point-balanced-labels

# run evaluator in dry-run mode
python evaluate/eval_point_pair_wise.py \
	--point-input evaluate/data/point_wise_sample_2.json \
	--dry-run --max-point-items 2
```

Configuration and secrets
-------------------------

Copy `.env.sample` to `.env` and set real API values when running real
evaluations. Do NOT commit secrets. Example:

```
OPENAI_API_KEY=
OPENAI_API_BASE=https://api.example.com/v1
```

Data preparation
----------------

- Place raw datasets or task artifacts where `build_original_data.py` can read
	them (use the script `--help` to see dataset-specific options). The builder
	script can produce `evaluate/data/memory_records.jsonl`.
- Use `build/convert_point_pair.py` to create point-wise and pair-wise
	evaluation payloads. The converter supports label balancing and several
	pair-construction strategies.
- The repository includes minimal example files under `evaluate/data/` for
	smoke-tests; these are intentionally small.

Key scripts (examples)
----------------------

Generate memory-records (example):

```bash
python build/build_original_data.py \
	--input build/data/sample_raw_dataset.jsonl \
	--output evaluate/data/memory_records.jsonl \
	--max_items 100
```

Convert to point/pair (example):

```bash
python build/convert_point_pair.py \
	--input evaluate/data/memory_records.jsonl \
	--output-dir evaluate/data \
	--dataset-name mydataset \
	--point-balanced-labels --point-balance-seed 42
```

Evaluate (example):

```bash
python evaluate/eval_point_pair_wise.py \
	--point-input evaluate/data/point_wise_mydataset.json \
	--model openai/gemini-3.1-flash-lite-preview \
	--api-key $OPENAI_API_KEY --api-base $OPENAI_API_BASE \
	--max-point-items 100
```

Common evaluation flags
-----------------------

- `--point-input` / `--pair-input`: input file paths (JSON/JSONL containing `records`)
- `--output`: custom output path; defaults to `evaluate/outputs_memory_v2/`
- `--model`: model identifier (script defaults defined in code)
- `--api-base`, `--api-key`: API endpoint and key (env or CLI)
- `--dry-run`: do not call external LLM (useful for CI/smoke-tests)
- `--num-workers`: parallel evaluation workers

Evaluation outputs
------------------

Evaluation produces a JSON output that includes `meta` (run config),
`point_wise` statistics and records, and `pair_wise` statistics and records. The
output includes model responses, parsed judgments, and usage metadata for
post-hoc analysis.

Release checklist
-----------------

Before publishing on GitHub, ensure the repository contains:

- `README.md` (this file)
- `requirements.txt` with pinned or minimal dependencies
- `.env.sample` showing required env vars (no secrets)
- small example data under `evaluate/data/` for smoke-tests
- `LICENSE`

Recommended extras
------------------

- Add CI smoke-tests in `.github/workflows/` that run `convert_point_pair.py --help` and `eval_point_pair_wise.py --dry-run`.
- Add `CONTRIBUTING.md` with contribution guidelines.
- Store prompt templates under a `prompts/` directory for versioning.

Security & privacy notes
------------------------

- Do NOT commit API keys or other secrets. Use `.env` and add it to `.gitignore`.
- Avoid committing large dataset files or model weights. Host them externally
	and provide download instructions in the README.

Contact
-------

For questions open an issue in the repository or contact the contributors.

