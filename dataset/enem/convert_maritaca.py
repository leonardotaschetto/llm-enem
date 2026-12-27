"""Convert the Maritaca AI ENEM dataset (Hugging Face) to this repo's format.

Source: https://huggingface.co/datasets/maritaca-ai/enem (Apache-2.0),
files 2023.jsonl / 2024.jsonl with 180 questions each. The output mirrors
the ENEM 2022 files (query/choices/gold/id/exam/area/prompt) in the three
prompt formats used by the evaluator, so 2023/2024 questions work in the
CLI and in the Streamlit UI exactly like the 2022 ones.

Conversion choices:
- Annulled questions (label "Anulado", one per year) are excluded.
- Area comes from the official ENEM layout: questions 1-45 Languages,
  46-90 Human Sciences, 91-135 Natural Sciences, 136-180 Mathematics.
- Figure positions are marked with [[placeholder]], in the question text
  and sometimes in the alternatives themselves (e.g. heredograms). For
  text-only models placeholders are replaced, in order, by the figures'
  textual descriptions (the dataset's ledor descriptions; every figure
  has one), or by "[Figura]" when no description is available. The
  original figure URLs and descriptions are kept in the output for
  future vision models.
- Few-shot/CoT prompts reuse the same three examples as ENEM 2022
  (code/prompt_builder.py), so formats stay comparable across years.

Usage:
    python convert_maritaca.py [--years 2023 2024] [--input-dir DIR]

Without --input-dir the .jsonl files are downloaded from Hugging Face.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from prompt_builder import cot_few_shot_pre_prompt, few_shot_pre_prompt  # noqa: E402

HF_URL = "https://huggingface.co/datasets/maritaca-ai/enem/resolve/main/{year}.jsonl"

FORMATS = {
    "0_shot": ("", "Resposta:"),
    "3_shot": (few_shot_pre_prompt, "Resposta:"),
    "cot_3_shot": (cot_few_shot_pre_prompt, "Explicação:"),
}


def area_for_number(number: int) -> str:
    if number <= 45:
        return "languages"
    if number <= 90:
        return "human-sciences"
    if number <= 135:
        return "natural-sciences"
    return "mathematics"


def render_row(question: str, alternatives: list[str], descriptions: list[str]):
    """Replace [[placeholder]] markers with figure descriptions, in order.

    Placeholders appear in the question text and, for questions whose
    alternatives are figures, in the alternatives; the descriptions list
    follows that same order.
    """
    remaining = iter(descriptions)

    def fill(text: str) -> str:
        while "[[placeholder]]" in text:
            text = text.replace(
                "[[placeholder]]", next(remaining, "[Figura]").strip(), 1
            )
        return text

    rendered_question = fill(question)
    rendered_alternatives = [fill(alt) for alt in alternatives]
    leftover = [d.strip() for d in remaining]
    if leftover:
        rendered_question = rendered_question.rstrip() + "\n" + "\n".join(leftover)
    return rendered_question, rendered_alternatives


def build_prompt(question: str, alternatives: list[str], fmt: str) -> str:
    pre_prompt, post_prompt = FORMATS[fmt]
    choices = "\n".join(f"{letter}. {alt}" for letter, alt in zip("ABCDE", alternatives))
    body = f"{question.strip()}\nAlternativas:\n{choices}\n{post_prompt}"
    return pre_prompt + body


def convert(rows: list[dict], year: int) -> dict[str, list[dict]]:
    """Return {format: [items]} in the ENEM 2022 file schema."""
    converted = {fmt: [] for fmt in FORMATS}
    for row in rows:
        if row["label"] == "Anulado":
            continue
        number = int(row["id"].split("_")[-1])
        question, alternatives = render_row(row["question"], row["alternatives"], row["description"])
        choices = "\n".join(f"{letter}. {alt}" for letter, alt in zip("ABCDE", alternatives))
        base = dict(
            query=f"{question.strip()}\nAlternativas:\n{choices}",
            choices=alternatives,
            gold="ABCDE".index(row["label"]),
            id=f"ENEM_{year}_{number}",
            exam=year,
            area=area_for_number(number),
            figures=row["figures"],
            description=row["description"],
            IU=row["IU"],
            ledor=row["ledor"],
        )
        for fmt in FORMATS:
            item = dict(base)
            item["prompt"] = build_prompt(question, alternatives, fmt)
            converted[fmt].append(item)
    return converted


def load_rows(year: int, input_dir: Path | None) -> list[dict]:
    if input_dir is not None:
        text = (input_dir / f"{year}.jsonl").read_text(encoding="utf-8")
    else:
        with urllib.request.urlopen(HF_URL.format(year=year)) as response:
            text = response.read().decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, default=[2023, 2024])
    parser.add_argument("--input-dir", type=Path, default=None,
                        help="read {year}.jsonl from here instead of downloading")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent
    for year in args.years:
        rows = load_rows(year, args.input_dir)
        converted = convert(rows, year)
        for fmt, items in converted.items():
            filename = f"enem_{'cot_' if fmt == 'cot_3_shot' else ''}{year}_{fmt.replace('cot_', '')}.json"
            with open(out_dir / filename, "w", encoding="utf-8") as f:
                json.dump(items, f, indent=4, ensure_ascii=False)
            print(f"{filename}: {len(items)} questions (from {len(rows)} rows)")


if __name__ == "__main__":
    main()
