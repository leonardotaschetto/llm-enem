<br />
<div align="center">
  <a href="https://github.com/viniciusarruda/llm-enem/">
    <img src="images/enem_logo.png" width="600">
  </a>
  <!-- <p align="center" >Source: <a href="https://download.inep.gov.br/enem/provas_e_gabaritos/2022_PV_impresso_D1_CD3.pdf">Enem 2020 - 1º Dia - Caderno 3</a></p> -->
  <h3 align="center">Solving the Enem exam with LLMs<br/><a href="https://llm-enem.streamlit.app/">Live Demo</a></h3>
</div>

## About

This repository aims to run LLMs on the [Enem](https://www.gov.br/inep/pt-br/areas-de-atuacao/avaliacao-e-exames-educacionais/enem), a Brazilian University Admission Exam.

It employs the approach from the paper [Evaluating GPT-3.5 and GPT-4 Models on Brazilian University Admission Exams
](https://arxiv.org/abs/2303.17003) with the dataset they have [relased](https://github.com/piresramon/gpt-4-enem/tree/main/data/enem), named `ENEM 2022`.

Originally evaluated models (2023, results below): GPT-3.5, GPT-4, Falcon 7B, LLaMA2 7B, and MariTalk. The code now targets current models (checked 2026-12-27): OpenAI's GPT-6 family (`gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra`) Maritaca AI's S5 family (`S5`, `S5-nano`, successors of MariTalk/Sabiá), and DeepSeek (`deepseek-flash`, `deepseek-v4-pro`). Any other model id also works: bare ids are routed by name, or use an explicit `provider:model` spec (`openai:...` / `maritaca:...` / `deepseek:...`).

The code was written aiming to have few dependencies and facilitate the use of LLMs other than OpenAI-based ones.

## Dataset

### ENEM 2022
The `ENEM 2022` dataset is available under the folder `dataset/enem` in a processed format ready to use with the LLMs. The processing procedure was done taking into consideration the [instructions](https://github.com/piresramon/gpt-4-enem/issues/1) given by the author with little modification. In order to replicate it, replace the original `write_out.py` file with the `dataset/enem/write_out.py` file.

<!-- For the three-shot formats, it was observed that three prompts have only two examples instead of three, and their ids are: `ENEM_2022_21`, `ENEM_2022_88`, and `ENEM_2022_143`. This issue has been [reported](https://github.com/piresramon/gpt-4-enem/issues/1) to the author. --> 

The original Enem exam used to build the `ENEM 2022` dataset can be downloaded [here](https://download.inep.gov.br/enem/provas_e_gabaritos/2022_PV_impresso_D1_CD3.pdf) and [here](https://download.inep.gov.br/enem/provas_e_gabaritos/2022_PV_impresso_D2_CD6.pdf).

### ENEM 2023 and ENEM 2024

The 2023 and 2024 questions come from the [maritaca-ai/enem](https://huggingface.co/datasets/maritaca-ai/enem) dataset on Hugging Face (Apache-2.0), converted to the same format as ENEM 2022 by `dataset/enem/convert_maritaca.py`. Each year has 179 questions (the full 180 minus one annulled question), covering all four areas, in the same three prompt formats: `enem_<year>_0_shot.json`, `enem_<year>_3_shot.json` and `enem_cot_<year>_3_shot.json`. Figure positions are replaced by the dataset's textual figure descriptions, so text-only models can answer figure questions; the original figure URLs are kept in each item's `figures` field for vision models.

Dataset names in the CLI and UI are `"<year> <format>"`, e.g. `"2024 Zero-shot"` or `"2023 Few-shot with Chain-of-Thought"`. The bare format names (`"Zero-shot"`, ...) remain as aliases for ENEM 2022.


## Installation

Note:
> Originally developed using `Windows 11` with `python 3.10.9`; the current code requires Python 3.10+ and the `openai>=1.0` SDK (the pre-1.0 SDK cannot talk to current models).


Clone this repository, create a new environment (recommended) and install the dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the commands below from the `code` folder. Reports are written to the
`reports` folder at the repository root (beware, this will overwrite the
current files for the same model).

Runs are checkpointed after every question
(`reports/<report>.checkpoint.json`): if a run is interrupted, re-running
the same command resumes where it stopped instead of paying again for
answers already obtained. Pass `--resume=False` to start from scratch.
Each report item also records token usage, finish reason, the model
actually served and elapsed time, so a run's cost can be audited.

Current models are reasoning models: they think before answering, so
`temperature=0` is no longer accepted. Instead, every evaluation sends an
explicit `reasoning_effort` (default `"medium"` for all models, so runs stay
comparable) and a `max_completion_tokens` cap that also covers the reasoning
tokens. Change it with `--reasoning_effort`, e.g. `"low"` for a cheaper/faster
run or `"high"`/`"xhigh"` for maximum effort (accepted values vary by
provider). Note the effort is not part of the report file name, so re-running
a model with a different effort overwrites its previous reports.

For the dataset, the options are: `Zero-shot`, `Few-shot`, and `Few-shot with Chain-of-Thought`, which evaluates the dataset files `enem_2022_0_shot.json`, `enem_2022_3_shot.json`, and `enem_cot_2022_3_shot.json`, respectively.

### Evaluate OpenAI LLMs

#### 1. Set the OpenAI API key:
Visit [OpenAI](https://help.openai.com/en/articles/4936850-where-do-i-find-my-secret-api-key) to retrieve your API key and add to your environment variable.

On Windows:
```powershell
$Env:OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

On Linux:
```bash
export OPENAI_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

#### 2. Run the evaluation script:

The default models are `gpt-6-luna` (efficient/cheap tier) and `gpt-6.2-sol`
(the recommended everyday model), mirroring the original
`gpt-3.5-turbo`/`gpt-4` pairing. `gpt-6.1-terra` (mid tier) and
`gpt-6.3-astra` (flagship) are also available, as is any other OpenAI model
id. Setting `OPENAI_BASE_URL` points the same code at any OpenAI-compatible
endpoint.

```bash
python evaluator.py evaluate --models "['gpt-6-luna', 'gpt-6.2-sol']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']"
```

To produce the `results.html` file with a summary table as in the [results section](#results), run:

```bash
python evaluator.py build_results_table --models "['gpt-6-luna', 'gpt-6.2-sol']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']" --output_filename "gpt_results.html"
```

### Evaluate Maritaca AI LLMs (S5)

Maritaca AI's API is OpenAI-compatible, so the same code evaluates the S5
family (successors of MariTalk/Sabiá) with a different key and endpoint,
selected automatically from the model name.

#### 1. Set the Maritaca API key:

```bash
export MARITACA_API_KEY="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

#### 2. Run the evaluation script:

```bash
python evaluator.py evaluate --models "['S5', 'S5-nano']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']"
```

```bash
python evaluator.py build_results_table --models "['S5', 'S5-nano']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']" --output_filename "s5_results.html"
```

### Evaluate DeepSeek LLMs

DeepSeek's API is also OpenAI-compatible (`https://api.deepseek.com`, no
`/v1` suffix), so the same code evaluates `deepseek-flash` (V4.1 Flash) and
`deepseek-v4-pro`. The old `deepseek-chat` / `deepseek-reasoner` names were
discontinued in 2026. Two provider quirks are handled for you: DeepSeek names
the output cap `max_tokens` (not `max_completion_tokens`), and its
`reasoning_effort` scale is `none`/`low`/`high`/`max`, so the default
`"medium"` is sent as `"high"` (DeepSeek's own default; `"none"` disables
thinking mode).

#### 1. Set the DeepSeek API key:

Create a key at [platform.deepseek.com/api_keys](https://platform.deepseek.com/api_keys) (prepaid balance required), then:

```bash
export DEEPSEEK_API_KEY="sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

#### 2. Run the evaluation script:

```bash
python evaluator.py evaluate --models "['deepseek-flash', 'deepseek-v4-pro']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']"
```

```bash
python evaluator.py build_results_table --models "['deepseek-flash', 'deepseek-v4-pro']" --dataset_names "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']" --output_filename "deepseek_results.html"
```

### Streamlit Demo

![Streamlit Demo](images/streamlit.png)

The streamlit demo is available for the current OpenAI (GPT-6), Maritaca AI (S5) and DeepSeek models; paste the corresponding API key in the UI (keys are never stored in the code).

```powershell
streamlit run streamlit_app.py
```

## Results

> The tables below are the historical 2023 results with the models of the time (`gpt-3.5-turbo-0613`, `gpt-4-0613`, MariTalk, Falcon-7B, LLaMA-2-7B). Current models have not been evaluated yet; run the commands above to produce new reports.

### GPT-3.5 and GPT-4 Models

[Evaluation](reports/gpt_results.html) on the `ENEM 2022` dataset, with the models `gpt-3.5-turbo-0613` and `gpt-4-0613`:

<table border="1px">
	<tr>
		<th rowspan=2>Area</th>
		<th colspan=3>gpt-3.5-turbo-0613</th>
		<th colspan=3>gpt-4-0613</th>
	</tr>
	<tr>
		<th>zero-shot</th>
		<th>three-shot</th>
		<th>three-shot<br>with CoT</th>
		<th>zero-shot</th>
		<th>three-shot</th>
		<th>three-shot<br>with CoT</th>
	</tr>
	<tr>
		<td>Languages and Codes</td>
		<td>25/33 (75.76%)</td>
		<td>28/33 (84.85%)</td>
		<td>25/33 (75.76%)</td>
		<td>30/33 (90.91%)</td>
		<td>29/33 (87.88%)</td>
		<td>30/33 (90.91%)</td>
	</tr>
	<tr>
		<td>Human Sciences</td>
		<td>34/37 (91.89%)</td>
		<td>33/37 (89.19%)</td>
		<td>33/37 (89.19%)</td>
		<td>35/37 (94.59%)</td>
		<td>36/37 (97.30%)</td>
		<td>35/37 (94.59%)</td>
	</tr>
	<tr>
		<td>Natural Sciences</td>
		<td>19/26 (73.08%)</td>
		<td>19/26 (73.08%)</td>
		<td>19/26 (73.08%)</td>
		<td>20/26 (76.92%)</td>
		<td>22/26 (84.62%)</td>
		<td>21/26 (80.77%)</td>
	</tr>
	<tr>
		<td>Mathematics</td>
		<td>11/22 (50.00%)</td>
		<td>3/22 (13.64%)</td>
		<td>6/22 (27.27%)</td>
		<td>8/22 (36.36%)</td>
		<td>10/22 (45.45%)</td>
		<td>16/22 (72.73%)</td>
	</tr>
	<tr>
		<td>Total</td>
		<td>89/118 (75.42%)</td>
		<td>83/118 (70.34%)</td>
		<td>83/118 (70.34%)</td>
		<td>93/118 (78.81%)</td>
		<td>97/118 (82.20%)</td>
		<td>102/118 (86.44%)</td>
	</tr>
</table>

Detailed results can be seen in the [`reports`](reports/) folder.

### MariTalk Model

[Evaluation](reports/maritalk_results.html) on the `ENEM 2022` dataset, with the model `MariTalk`:

<table border="1px">
	<tr>
		<th rowspan=2>Area</th>
		<th colspan=3>MariTalk</th>
	</tr>
	<tr>
		<th>zero-shot</th>
		<th>three-shot</th>
		<th>three-shot<br>with CoT</th>
	</tr>
	<tr>
		<td>Languages and Codes</td>
		<td>15/33 (45.45%)</td>
		<td>20/33 (60.61%)</td>
		<td>18/33 (54.55%)</td>
	</tr>
	<tr>
		<td>Human Sciences</td>
		<td>22/37 (59.46%)</td>
		<td>22/37 (59.46%)</td>
		<td>31/37 (83.78%)</td>
	</tr>
	<tr>
		<td>Natural Sciences</td>
		<td>15/26 (57.69%)</td>
		<td>10/26 (38.46%)</td>
		<td>15/26 (57.69%)</td>
	</tr>
	<tr>
		<td>Mathematics</td>
		<td>6/22 (27.27%)</td>
		<td>1/22 (4.55%)</td>
		<td>5/22 (22.73%)</td>
	</tr>
	<tr>
		<td>Total</td>
		<td>58/118 (49.15%)</td>
		<td>53/118 (44.92%)</td>
		<td>69/118 (58.47%)</td>
	</tr>
</table>

Detailed results can be seen in the [`reports`](reports/) folder.

### Falcon-7B and LLaMA-2-7B Models

The [evaluation](unreleased-reports/results.html) on the `ENEM 2022` dataset, with the models `Falcon-7B` and `LLaMA-2-7B`, was done using the Hugging Face Inference Endpoints. These models require a further investigation on how to build better prompts and how to automate the interpretation of their outputs. 
As can be seen in the detailed [`reports`](unreleased-reports/) folder, there are several issues, such as mixing english with portuguese, answering with gibberish text, and badly formatted answers. Thus, the [`results`](unreleased-reports/results.html) table **should not** be considered, being kept in the repository for informational purposes only.

## Citation

If you use the `ENEM 2022` dataset in your research, even the processed version released in this repository, please cite the [original work](https://github.com/piresramon/gpt-4-enem/tree/main#citation).

Also, if you use this code or the results published in this repository in your research, please cite:

```bibtex
@misc{arruda2023,
  author = {Vinicius Arruda},
  title = {Solving the Enem exam with LLMs},
  year = {2023},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/viniciusarruda/llm-enem}},
}
```


