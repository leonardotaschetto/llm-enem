import os
import re
import json
import fire
import time
from chat_completion_wrapper import ChatCompletionWrapper
from tqdm import tqdm
from pathlib import Path

AREA_MAP = {
    "languages": "Languages and Codes",
    "human-sciences": "Human Sciences",
    "natural-sciences": "Natural Sciences",
    "mathematics": "Mathematics",
}

# Dataset names are "<year> <format>". The bare format names are kept as
# aliases for ENEM 2022 so old commands and report file names still work.
DATASET_TO_FILENAME = {
    "Zero-shot": "enem_2022_0_shot.json",
    "Few-shot": "enem_2022_3_shot.json",
    "Few-shot with Chain-of-Thought": "enem_cot_2022_3_shot.json",
    "2022 Zero-shot": "enem_2022_0_shot.json",
    "2022 Few-shot": "enem_2022_3_shot.json",
    "2022 Few-shot with Chain-of-Thought": "enem_cot_2022_3_shot.json",
    "2023 Zero-shot": "enem_2023_0_shot.json",
    "2023 Few-shot": "enem_2023_3_shot.json",
    "2023 Few-shot with Chain-of-Thought": "enem_cot_2023_3_shot.json",
    "2024 Zero-shot": "enem_2024_0_shot.json",
    "2024 Few-shot": "enem_2024_3_shot.json",
    "2024 Few-shot with Chain-of-Thought": "enem_cot_2024_3_shot.json",
}

# Canonical names shown in the UI (one per year/format, no aliases).
DATASET_NAMES = [name for name in DATASET_TO_FILENAME if name[0].isdigit()]

DATASET_TO_TITLE = {
    "Zero-shot": "zero-shot",
    "Few-shot": "three-shot",
    "Few-shot with Chain-of-Thought": "three-shot<br>with CoT",
    **{
        f"{year} {fmt}": f"{year}<br>{title}"
        for year in (2022, 2023, 2024)
        for fmt, title in [
            ("Zero-shot", "zero-shot"),
            ("Few-shot", "three-shot"),
            ("Few-shot with Chain-of-Thought", "three-shot<br>with CoT"),
        ]
    },
}

REPO_ROOT = Path(__file__).parent.parent.resolve()
REPORTS_DIR = REPO_ROOT / "reports"

# Current models (checked 2026-12-27). The old defaults
# (gpt-3.5-turbo-0613 / gpt-4-0613, and MariTalk) are long retired.
# OpenAI: gpt-6-luna is the efficient/cheap tier, gpt-6.1-terra the
# mid tier, gpt-6.2-sol the recommended everyday model and
# gpt-6.3-astra the flagship for the hardest tasks.
# Maritaca AI: S5 is the current flagship (successor of MariTalk/Sabiá)
# and S5-nano its compact, open-weights version.
# DeepSeek: deepseek-flash (V4.1 Flash) and deepseek-v4-pro; the old
# deepseek-chat / deepseek-reasoner names were discontinued in 2026.
CURRENT_MODELS = [
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "S5",
    "S5-nano",
    "deepseek-flash",
    "deepseek-v4-pro",
]

# Cheap tier + recommended everyday model, mirroring the original
# gpt-3.5-turbo / gpt-4 pairing.
DEFAULT_MODELS = ["gpt-6-luna", "gpt-6.2-sol"]

# provider -> (API-key environment variable, base URL or None for the
# SDK default, which also honours OPENAI_BASE_URL)
PROVIDERS = {
    "openai": ("OPENAI_API_KEY", None),
    "maritaca": ("MARITACA_API_KEY", "https://chat.maritaca.ai/api"),
    # No /v1 suffix: the OpenAI-format endpoint is api.deepseek.com/chat/completions
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com"),
}


def parse_model(model: str) -> tuple[str, str]:
    """Split a model spec into (provider, model_id).

    Accepts an explicit ``provider:model`` spec (``openai:gpt-6.2-sol``,
    ``maritaca:S5``, ``deepseek:deepseek-flash``) or a bare model id,
    routed by name: S5/Sabiá ids go to Maritaca, deepseek-* ids to
    DeepSeek, everything else to OpenAI (or to the OpenAI-compatible
    endpoint in ``OPENAI_BASE_URL``). Bare ids are not whitelisted, so
    future model ids work without a code change.
    """
    if ":" in model:
        provider, model_id = model.split(":", 1)
        provider = provider.lower()
        if provider not in PROVIDERS:
            raise ValueError(
                f"Unknown provider {provider!r} in {model!r}. "
                f"Available providers: {', '.join(PROVIDERS)}."
            )
        return provider, model_id

    if model.lower().startswith(("s5", "sabia")):
        return "maritaca", model
    if model.lower().startswith("deepseek"):
        return "deepseek", model
    return "openai", model


def _supports_reasoning_effort(provider: str, model_id: str) -> bool:
    model_id = model_id.lower()
    if provider == "deepseek":
        return True  # thinking mode is on by default; effort controls it
    if provider == "maritaca":
        return model_id.startswith("s5") or "thinking" in model_id
    # OpenAI reasoning families: GPT-5/GPT-6 and the o-series.
    return re.match(r"(gpt-[56]|o[134])([-.]|$)", model_id) is not None


def get_llm(model, api_key: str | None = None, reasoning_effort: str | None = "medium"):
    provider, model_id = parse_model(model)
    env_var, base_url = PROVIDERS[provider]

    key = api_key or os.environ.get(env_var)
    if not key:
        raise ValueError(
            f"You need to set {env_var} in your environment variable "
            f"to evaluate {model}."
        )

    if provider == "deepseek" and reasoning_effort is not None:
        # DeepSeek accepts none/low/high/max and maps medium/xhigh to
        # high (minimal to low); translate explicitly so the request
        # that is sent is the effort that actually runs.
        reasoning_effort = {"medium": "high", "xhigh": "high", "minimal": "low"}.get(
            reasoning_effort, reasoning_effort
        )

    return ChatCompletionWrapper(
        model=model_id,
        log=False,
        api_key=key,
        base_url=base_url,
        # Explicit (instead of each provider's default) so runs are
        # comparable and reproducible; dropped for models that do not
        # accept the parameter.
        reasoning_effort=reasoning_effort if _supports_reasoning_effort(provider, model_id) else None,
        # DeepSeek kept the legacy field name for the output cap.
        max_tokens_field="max_tokens" if provider == "deepseek" else "max_completion_tokens",
    )


def report_filename(model: str, dataset_name: str) -> str:
    # Model specs may contain characters that are invalid in file names
    # on some systems (e.g. "openai:gpt-6.2-sol"); old report names are
    # unchanged by this sanitisation.
    safe_model = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
    return f"{safe_model}_{DATASET_TO_FILENAME[dataset_name]}"


def format_enem_dataset(dataset: list[dict]) -> dict:
    """return the list of dicts into a data dict splitting by area and then by id"""

    new_dataset = {}
    for d in dataset:
        area = AREA_MAP[d["area"]]
        if area not in new_dataset:
            new_dataset[area] = {}
        assert d["id"] not in new_dataset[area]
        new_dataset[area][d["id"]] = d

    return new_dataset


def get_formatted_answer(question, answer):
    gold = ["A.", "B.", "C.", "D.", "E."][question["gold"]]
    pred = answer

    # regex processing. Useful for zero-shot
    match_1 = re.findall(r"(?:|[Ll]etra |[Aa]lternativa )([ABCDE])\.", pred)
    match_2 = re.findall(r"(?:|[Ll]etra |[Aa]lternativa )([ABCDE])", pred)
    if len(match_1) > 0:
        pred = match_1[-1] + "."
    elif len(match_2) > 0:
        pred = match_2[-1] + "."
    else:
        print(f"Regex failed at processing {pred=}")
        print(f"{gold=}, {pred=}")

    return pred, gold


def get_dataset(dataset_name):
    filename = DATASET_TO_FILENAME[dataset_name]
    with open(REPO_ROOT / "dataset" / "enem" / filename, "r", encoding="utf-8") as f:
        data = json.load(f)
    return format_enem_dataset(data)


def _write_json_atomic(path: Path, payload) -> None:
    """Write JSON via a temp file + rename, so a crash mid-write cannot
    leave a truncated report/checkpoint behind."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def _checkpoint_path(model: str, dataset_name: str) -> Path:
    return REPORTS_DIR / (report_filename(model, dataset_name) + ".checkpoint.json")


def _load_checkpoint(model: str, dataset_name: str, reasoning_effort):
    """Return {question_id: report_item} from a previous interrupted run.

    The checkpoint records the model, dataset and reasoning_effort it was
    produced with; resuming with different settings is an error rather
    than silently mixing answers from two configurations (the effort is
    not part of the report file name). Delete the checkpoint file to
    start that model/dataset from scratch.
    """
    path = _checkpoint_path(model, dataset_name)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        checkpoint = json.load(f)
    expected = {
        "model": model,
        "dataset_name": dataset_name,
        "reasoning_effort": reasoning_effort,
    }
    actual = {key: checkpoint.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            f"Checkpoint {path} was produced with {actual}, not {expected}. "
            "Delete it to start from scratch, or re-run with the original settings."
        )
    return {item["id"]: item for item in checkpoint.get("report", [])}


def _save_checkpoint(model: str, dataset_name: str, reasoning_effort, report: list) -> None:
    _write_json_atomic(
        _checkpoint_path(model, dataset_name),
        {
            "model": model,
            "dataset_name": dataset_name,
            "reasoning_effort": reasoning_effort,
            "report": report,
        },
    )


def _usage_dict(llm):
    usage = getattr(llm, "last_usage", None)
    if usage is None:
        return None
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    return usage if isinstance(usage, dict) else str(usage)


def evaluate(
    models: list[str] = DEFAULT_MODELS,
    dataset_names: list[str] = ["Zero-shot", "Few-shot", "Few-shot with Chain-of-Thought"],
    reasoning_effort: str | None = "medium",
    resume: bool = True,
):
    """Evaluates LLMs on Enem

    Args:
        models (list[str]): List of LLMs, as bare ids or provider:model
            specs. Defaults to "['gpt-6-luna', 'gpt-6.2-sol']". Use e.g.
            "['S5', 'S5-nano']" for Maritaca AI models or
            "['deepseek-flash', 'deepseek-v4-pro']" for DeepSeek.
        dataset_names (list[str]): List of dataset names. Defaults to "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']".
        reasoning_effort (str): How much reasoning models think before
            answering ("none", "low", "medium", "high", ... depending on
            the provider). Defaults to "medium" for every model so runs
            stay comparable; note it is not part of the report file name,
            so changing it overwrites previous reports for the same model.
        resume (bool): Reuse answers already paid for in an interrupted
            run. After every question the partial report is checkpointed
            next to the final report (``<report>.checkpoint.json``); a
            re-run with the same model/dataset/effort skips those
            questions instead of paying for them again. The checkpoint
            is removed once the dataset finishes. Pass ``--resume=False``
            to ignore and discard any checkpoint.
    """
    REPORTS_DIR.mkdir(exist_ok=True)
    # getting anwers
    for model in tqdm(models, desc="Evaluating all"):
        llm = get_llm(model, reasoning_effort=reasoning_effort)
        for dataset_name in tqdm(dataset_names, desc=f"Evaluating model {model}", leave=False):
            dataset = get_dataset(dataset_name)
            done = _load_checkpoint(model, dataset_name, reasoning_effort) if resume else {}
            if done:
                print(f"Resuming {model} / {dataset_name}: {len(done)} answers already checkpointed.")
            report = []
            for area, questions_by_area in dataset.items():
                for question in tqdm(questions_by_area.values(), desc=f"Evaluating area {area}", leave=False):
                    assert area == AREA_MAP[question["area"]]
                    if question["id"] in done:
                        report.append(done[question["id"]])
                        continue
                    llm.new_session()
                    start = time.time()
                    answer = llm(question["prompt"])
                    elapsed_s = round(time.time() - start, 2)
                    pred, gold = get_formatted_answer(question, answer)
                    report.append(
                        dict(
                            id=question["id"],
                            response=answer,
                            pred=pred,
                            gold=gold,
                            area=question["area"],
                            # Provenance/cost accounting for this answer;
                            # build_results_table ignores the extra keys.
                            model_served=getattr(llm, "last_model", None),
                            finish_reason=getattr(llm, "last_finish_reason", None),
                            elapsed_s=elapsed_s,
                            usage=_usage_dict(llm),
                        )
                    )
                    # Checkpoint after every paid answer: a crash, a
                    # timeout or Ctrl-C loses at most the question in
                    # flight, not the whole 118-question dataset.
                    _save_checkpoint(model, dataset_name, reasoning_effort, report)
            _write_json_atomic(REPORTS_DIR / report_filename(model, dataset_name), report)
            _checkpoint_path(model, dataset_name).unlink(missing_ok=True)


def build_results_table(
    output_filename: str = None,
    models: list[str] = DEFAULT_MODELS,
    dataset_names: list[str] = ["Zero-shot", "Few-shot", "Few-shot with Chain-of-Thought"],
):
    """Build the results table from the evaluation reports

    Args:
        models (list[str]): List of LLMs. Defaults to "['gpt-6-luna', 'gpt-6.2-sol']".
        dataset_names (list[str]): List of dataset names. Defaults to "['Zero-shot', 'Few-shot', 'Few-shot with Chain-of-Thought']".
    """
    # getting acc
    table = {}
    for model in models:
        table[model] = {}
        for dataset_name in dataset_names:
            table[model][dataset_name] = {
                "is_correct": {v: 0 for v in list(AREA_MAP.values()) + ["Total"]},
                "count": {v: 0 for v in list(AREA_MAP.values()) + ["Total"]},
            }

            with open(REPORTS_DIR / report_filename(model, dataset_name), "r", encoding="utf-8") as f:
                report = json.load(f)

            for item in report:
                is_correct = item["pred"] == item["gold"]
                table[model][dataset_name]["is_correct"][AREA_MAP[item["area"]]] += is_correct
                table[model][dataset_name]["is_correct"]["Total"] += is_correct
                table[model][dataset_name]["count"][AREA_MAP[item["area"]]] += 1
                table[model][dataset_name]["count"]["Total"] += 1

    # formatting as html table
    html_table = '<table border="1px">\n'

    html_table += "\t<tr>\n"
    html_table += f"\t\t<th rowspan=2>Area</th>\n"
    for model in models:
        html_table += f"\t\t<th colspan={len(dataset_names)}>{model}</th>\n"
    html_table += "\t</tr>\n"

    html_table += "\t<tr>\n"
    for model in models:
        for dataset_name in dataset_names:
            html_table += f"\t\t<th>{DATASET_TO_TITLE[dataset_name]}</th>\n"
    html_table += "\t</tr>\n"

    for area in list(AREA_MAP.values()) + ["Total"]:
        html_table += "\t<tr>\n"
        html_table += f"\t\t<td>{area}</td>\n"
        for model in models:
            for dataset_name in dataset_names:
                is_correct = table[model][dataset_name]["is_correct"][area]
                count = table[model][dataset_name]["count"][area]
                acc = is_correct / count
                html_table += f"\t\t<td>{is_correct}/{count} ({acc:.2%})</td>\n"
        html_table += "\t</tr>\n"

    html_table += "</table>"

    if output_filename is None:
        output_filename = (
            "_".join(
                [re.sub(r"[^A-Za-z0-9._-]+", "-", model) for model in models]
                + [DATASET_TO_FILENAME[dataset_name] for dataset_name in dataset_names]
            )
            + ".html"
        )
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / output_filename, "w", encoding="utf-8") as f:
        f.write(html_table)


if __name__ == "__main__":
    fire.Fire(
        {
            "evaluate": evaluate,
            "build_results_table": build_results_table,
        }
    )
