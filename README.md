![Mallamar — closed-loop chemistry](assets/mallamar-banner.png)

# Mallamar

Mallamar runs closed-loop experiments to optimize oscillation quality and signal
quality in the Belousov–Zhabotinsky (BZ) reaction. Its language-model agents run
quality control, select batches of six conditions, coordinate the robot through a
shared mailbox, and score the measurements to plan the next batch. The same
workflow can replay recorded measurements.

In mixed campaigns, Mallamar uses reference papers and past results to form and
revise hypotheses. It guides batch selection by choosing which Bayesian
optimization proposals from ALICE ([GitHub](https://github.com/schwallergroup/alice))
to test and adding conditions that probe those hypotheses.

## Method

| Campaign mode | ALICE BO points | LLM-selected points | Reference papers |
| --- | ---: | ---: | --- |
| `bo` | 6 | 0 | Optional |
| `bo-llm` (default) | 3 | 3 | Required |
| `llm` | 0 | 6 | Required |

A chat model coordinates every mode. The bundled ALICE backend uses T5Gemma
s-s-prefixlm, embedding fine-tuning and qLogNParEGO.
[ALICE configuration](agent_lg/configs/t5gemma_s_joint.yaml)

### Campaign workflow

```text
PROCEDURE RunCampaign(mode, n_batches, replay, resume, approval):
    pool ← LoadCandidatePool()
    state ← RestoreCheckpoint() IF resume ELSE NewCampaignState()
    IF replay AND NOT resume: MaskRecordedOutcomes(pool)
    assisted ← mode ∈ {"bo-llm", "llm"}
    IF assisted: papers ← LoadReferencePapers()

    FOR i ← state.completed_batches + 1 TO n_batches:
        qc ← SimulateQC() IF replay ELSE RunQC()
        IF qc ≠ PASS: PAUSE

        scored ← ScoredRows(pool)
        IF assisted:
            evidence ← AgentMemory(scored)
            hypothesis ← UpdateHypothesis(papers, evidence)
        IF scored = ∅:
            bo ← SobolSample(pool)
        ELSE:
            model ← FitTwoObjectiveGPWithT5Gemma(scored)
            bo ← qLogNParEGO(model, pool)

        llm ← ∅
        IF assisted: llm ← MatchToPool(Propose(hypothesis), pool)
        batch ← SelectByMode(mode, bo, llm)
        IF NOT SixDistinctUnmeasured(batch, pool): PAUSE
        IF approval: RequireOperatorApproval(batch)

        IF replay:
            results ← RevealRecordedMeasurements(batch)
        ELSE:
            results ← CollectRobotMeasurements(batch)
        UpdatePoolAndRewards(pool, batch, results)
        SaveBatchAndCheckpoint(i, pool)

    WriteCampaignReport()
    WriteCompletionRecord()
```

[Campaign graph](agent_lg/graph.py) · [BO proposals](agent_lg/tools/bo.py)

## Install

Create the Conda environment from the repository root.

```bash
conda env create -f environment.yaml
conda activate mallamar
```

Or run `pip install .` in a Python 3.11 environment.
[Dependencies](requirements.txt) · [Tested package versions](replay-environment.txt)

GPU execution requires a compatible NVIDIA driver and PyTorch installation.

### Ollama setup

Start Ollama with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve`. In another terminal,
run `ollama pull qwen3.5:27b`. Use a cached T5Gemma encoder or request access on
Hugging Face and run `hf auth login`. [T5Gemma encoder](https://huggingface.co/google/t5gemma-s-s-prefixlm)

## Replay a measured dataset without a robot

Run two BO-only batches with simulated QC on the
[294-condition measured grid](datasets/Grid_search.csv). Replay reveals each
recorded measurement only when its candidate is selected.

Run this command from the repository root.

```bash
repo_root="$PWD"
mkdir -p "$repo_root/runs"
run_dir=$(mktemp -d "$repo_root/runs/grid-replay.XXXXXX")
cd "$run_dir"

mallamar --dry-run --replay-data "$repo_root/datasets/Grid_search.csv" \
  --db "$PWD/pool.csv" --checkpoint-db "$PWD/checkpoints.sqlite" \
  --campaign-mode bo --reward-mode recompute --n_bo_iters 2 \
  --thread-id reviewer-grid-replay --backend openai --model qwen3.5:27b \
  --base-url http://127.0.0.1:11434/v1 --api-key ollama --auto-approve
```

Two batches reveal 12 measurements in `pool.csv`. The run also writes
`checkpoints.sqlite`, `campaign_report.md` and records under `.mallamar/`.

The demo uses the final campaign rewards. The SI benchmarks use the original
Campaign 1 objectives with normalization fixed across the measured grid.

### Install and runtime

| GPU | Clean install | Two-batch replay |
| --- | ---: | ---: |
| NVIDIA H100 | 2 min 31 s | 6 min 14 s |
| NVIDIA L40S (48 GB) | 1 min 56 s | 15 min 07 s |
| NVIDIA H100 MIG (24 GB profile) | 2 min 07 s | 17 min 21 s |

GPU tests used RHEL 9.4, Python 3.11.15, PyTorch 2.6.0+cu124 and Ollama 0.40.1.
On macOS 27.2 (Apple M5 Pro, 24 GB), installation took 2 min 01 s with Python
3.11.15 and Xcode Command Line Tools. Timings exclude model downloads.

### Use your own replay data

Use one measurement per distinct composition, with the four concentration
columns from the [candidate CSV](#candidate-csv) and the raw fields
`interp_period_mean_s`, `interp_period_std_s`, `interp_maxima_mean_V`,
`interp_maxima_std_V`, `interp_amplitude_mean_V`, `interp_amplitude_std_V`,
`total_time_s` and `n_osc`. For failed experiments, use `n_osc=0` and leave
undefined oscillation fields empty. `failure_mode` is optional.

Mallamar calculates rewards from the measurements. Use `--reward-mode recompute`
(the replay default) or `freeze`.

## Run a live campaign

### Candidate CSV

Copy the [10,000-condition BZ pool](datasets/mallamar_bz_pool_10k.csv) into a new
campaign workspace. Mallamar updates that copy as results arrive.

```bash
cp /path/to/mallamar/datasets/mallamar_bz_pool_10k.csv pool.csv
```

| Required column | Contents |
| --- | --- |
| `prompt` | Reaction description matching the candidate concentrations |
| `conc_MA_M`, `conc_NaBrO3_M`, `conc_H2SO4_M`, `conc_Ru_M` | Concentrations in mol/L |
| `exp_id` | Unique experiment ID for an attempted candidate |
| `reward_oscillation`, `reward_signal` | Rewards for a scored candidate |

Leave IDs and rewards empty for unattempted candidates. Keep the row order,
concentrations and prompts fixed during a campaign.

### Robot connection

Create `.env` in the campaign workspace.

```dotenv
OCEAN_MAILBOX_ROOT=/absolute/path/to/controller
OCEAN_RESULTS_DB=/absolute/path/to/experiments_db.txt
```

Mallamar and the robot controller exchange commands and status through the
shared mailbox. The controller writes measurements to `OCEAN_RESULTS_DB`.
[Mailbox protocol](agent_lg/scripts/io_mailbox.py) · [Robot worker](agent_lg/scripts/robot.py) · [Raw metrics](agent_lg/rewards.py)

### Start a campaign

For `bo-llm` or `llm`, place reference papers (PDF, TXT or MD) in
`references/papers`. For `bo`, omit `--papers`. Run Mallamar from the campaign workspace.

```bash
mallamar --db pool.csv --papers references/papers \
  --campaign-mode bo-llm --memory-order csv --reward-mode recompute \
  --backend openai --model qwen3.5:27b \
  --base-url http://127.0.0.1:11434/v1 --api-key ollama \
  --n_bo_iters 5 --thread-id campaign-1 --checkpoint-db checkpoints.sqlite
```

Agent memory uses up to 60 scored rows. `--memory-order csv` (default) takes
them from the end of the CSV. `--memory-order latest-picked` takes the most
recently selected rows.

Live runs require successful QC before each batch and ask for operator approval
by default. [QC settings](agent_lg/config.py)

For Anthropic, set `ANTHROPIC_API_KEY` and omit the backend, model, URL and API
key flags from the example.

### Reward modes

| `--reward-mode` | Behavior |
| --- | --- |
| `recompute` | Refit normalization after each batch |
| `freeze` | Fit normalization once and reuse it |
| `off` (live default) | Leave supplied rewards unchanged |

Normalization requires at least two successful measurements. `freeze` can reuse
an existing `reward_norm.json`.

## Inspect and resume

```bash
mallamar --status --thread-id campaign-1 --checkpoint-db checkpoints.sqlite
mallamar --resume --thread-id campaign-1 --checkpoint-db checkpoints.sqlite
```

For the replay example, use `reviewer-grid-replay` as the thread ID. Run from the
original workspace with the pool, checkpoint and `.mallamar/` records in place.
Keep any replay source CSV at its original path. An unresolved robot submission
requires controller evidence before resuming.

## Python API

```python
from agent_lg import run_agent, resume_agent

thread = run_agent(
    "Run five batches with QC before each.",
    db_path="pool.csv", papers_dir="references/papers",
    campaign_mode="bo-llm", memory_order="csv", n_bo_iters=5,
    reward_mode="recompute", backend="openai", model_name="qwen3.5:27b",
    base_url="http://127.0.0.1:11434/v1", api_key="ollama",
    checkpoint_db="checkpoints.sqlite",
)

resume_agent(thread, checkpoint_db="checkpoints.sqlite")
```

## Adapt Mallamar to another reaction

The BZ workflow uses numeric candidate variables, two objectives and six
experiments per batch. For another reaction, update the candidate variables and
units, prompts, reward functions and measurement collection. Validate with
measured data in replay before running the new workflow on hardware.

[Candidate schema](agent_lg/services/protocols.py) · [Prompts](agent_lg/prompts) · [Scoring](agent_lg/rewards.py) · [Result collection](agent_lg/tools/robot.py)

## License

[Apache-2.0](LICENSE) · [Upstream attributions](NOTICE) · [Bundled ALICE license](vendor/alice/LICENSE-ALICE)
