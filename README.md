# Agree-or-Ask (AoA)

Code for [*When Is Information Seeking Enough? An Agreement-Based Stopping Rule for Text-Only Agentic LLMs on Visual Questions*](https://arxiv.org/abs/2612.01097).

![Overview of AoA](assets/figure1_overview.png)

A frozen VLM, the Perception Module, describes the image and answers sub-questions; the question, the options and the candidate
answers are not part of its prompt templates. A text-only LLM, the Reasoning Module, draws two samples per round: sample 1 reads a
strict description of the image and sample 2 a type-aware one, both question-agnostic, and both samples read the shared history of
sub-questions and answers. The loop stops when the two samples agree; once sub-answers have been added, the agreement has to recur
in a persistence round. Otherwise, the sub-questions of the samples, or questions that discriminate between their answers, are
sent to the VLM. After three rounds that query the VLM, each sample gives a forced answer, and the most frequent answer of the loop
is returned.

![Two trajectories of AoA](assets/figure2_examples.png)

Two trajectories of AoA with Qwen2.5-VL-7B and Qwen3-32B (excerpts): (a) a misreading of the type-aware description is corrected
through the disagreement of the samples; (b) a perception failure, where the samples do not agree and the forced vote is wrong.

`--variant` sets how the two descriptions are assigned to the samples: `split` (default) is AoA; `both` (AoA-Both: both samples
read both descriptions in every draw) and `switch` (AoA-Switch: as AoA in the first draw, as AoA-Both in all later draws) are the
two other assignments compared in the paper.

## Setup

```bash
pip install -r requirements.txt
```

MathVista (testmini), MathVision, WeMath and LogicVista are read from the TSV files of
[VLMEvalKit](https://github.com/open-compass/VLMEvalKit), in `$LMUData` or the folder given by `--data-dir`:

```bash
mkdir -p data
for f in MathVista_MINI MathVision WeMath LogicVista; do
  wget -P data https://opencompass.openxlab.space/utils/VLMEval/$f.tsv
done
```

MMMU (validation) is downloaded from the Hugging Face dataset `MMMU/MMMU`.

## Settings

| Setting | VLM | LLM |
|---|---|---|
| 3B + 8B | Qwen/Qwen2.5-VL-3B-Instruct | Qwen/Qwen3-8B |
| RACRO + 8B | KaiChen1998/RACRO-7B-CRO | Qwen/Qwen3-8B |
| 7B + 4B | Qwen/Qwen2.5-VL-7B-Instruct | Qwen/Qwen3-4B |
| 7B + 32B | Qwen/Qwen2.5-VL-7B-Instruct | Qwen/Qwen3-32B |

Both modules are served with vLLM, the VLM as `vlm` and the LLM as `llm`. For example, 3B + 8B on one GPU:

```bash
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --served-model-name vlm --port 8000 --gpu-memory-utilization 0.22 \
  --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' \
  --mm-processor-kwargs '{"max_pixels": 1003520, "min_pixels": 200704}' --seed 0
vllm serve Qwen/Qwen3-8B --served-model-name llm --port 8001 --gpu-memory-utilization 0.70 \
  --max-model-len 24576 --seed 0
```

Qwen3-32B is served with `--tensor-parallel-size 2`.

## Running

```bash
python run.py --benchmark mathvista --llm-name Qwen/Qwen3-8B
```

`--benchmark` is one of `mathvista`, `mathvision`, `mmmu`, `wemath` and `logicvista`.

Each line of `outputs/<benchmark>_<variant>.jsonl` holds the item `id`, the final `answer` parsed from the loop, the `response`
(the visible reply of the sample that gave this answer), `gold` and `category`, the two descriptions, the history of sub-questions
and answers, the decisions and answers of every draw, and the number of calls to each module.

## Evaluation

The paper scores with VLMEvalKit at commit `0da42cd`, with `gpt-4o-mini-2024-07-18` as the judge.

- Main results (Table 1): the `response` field, with the unmodified VLMEvalKit (WeMath: Score (Strict); MMMU: VLMEvalKit's MMMU
  evaluation, `mcq_vanilla_eval` with `dataset_name="MMMU_DEV_VAL"`, on the questions and answers of the Hugging Face validation
  split).
- Comparisons between runs (ablations and the other two assignments of the descriptions): the `answer` field, scored in the same
  way.
