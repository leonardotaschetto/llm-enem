import os
import traceback
import streamlit as st
from chat_completion_wrapper import (
    LoadingModelError,
    DisabledEndpointError,
    AuthenticationError,
)
from prompt_builder import get_prompt
from logger import logger
from evaluator import CURRENT_MODELS, DATASET_NAMES, get_dataset, get_formatted_answer, get_llm, parse_model

LOG_STDOUT = True
ENABLE_DOWNLOAD_LOG = True


st.set_page_config(page_title="LLM Enem", layout="wide")


@st.cache_resource
def get_cached_dataset(dataset_name):
    return get_dataset(dataset_name)


def set_dataset():
    st.session_state["dataset"] = get_cached_dataset(st.session_state["dataset_name"])


def show_dataset():
    for question in st.session_state["dataset"][st.session_state["selected_question_area"]].values():
        with st.expander(question["id"], expanded=False):
            st.subheader("Question")
            st.markdown(question["query"].replace("\n", "\n\n"))


def get_input_source_option():
    if st.session_state["input_source"] == "Enem":
        question = st.session_state["dataset"][st.session_state["selected_question_area"]][
            st.session_state["selected_question"]
        ]
    else:
        question = {
            "prompt": get_prompt(
                st.session_state["prompt_type"],
                question_header=st.session_state["question_header"],
                question_statement=st.session_state["question_statement"],
                question_choice_A=st.session_state["question_choice_A"],
                question_choice_B=st.session_state["question_choice_B"],
                question_choice_C=st.session_state["question_choice_C"],
                question_choice_D=st.session_state["question_choice_D"],
                question_choice_E=st.session_state["question_choice_E"],
            )
        }

    return question


def set_llm():
    api_key = st.session_state.get("api_key", "")
    if len(api_key) == 0:
        return
    try:
        st.session_state["llm"] = get_llm(st.session_state["model"], api_key=api_key)
    except (AuthenticationError, ValueError):
        st.error("Incorrect API key provided.", icon="🚫")
        logger(observation="ERROR", content=traceback.format_exc())
        logger.save()
    else:
        st.session_state["model_changed"] = False


def generate():
    question = get_input_source_option()

    with st.spinner("Generating answer..."):
        st.session_state["llm"].new_session()
        answer = st.session_state["llm"](question["prompt"])

    st.divider()
    st.subheader("Answer")
    st.markdown(answer)

    if st.session_state["input_source"] == "Enem":
        pred, gold = get_formatted_answer(question, answer)
        logger(observation="After processing LLM output", content=pred)
        if pred == gold:
            logger(observation="Result", content="Answer is correct!")
            st.markdown("✅ Answer is correct!")
        else:
            logger(observation="Result", content="Answer is incorrect!")
            st.markdown("❌ Answer is incorrect!")
            st.markdown(f"The expected answer is:\n\n{gold} {question['choices'][question['gold']]}")

    with st.expander("Data details"):
        st.json(question)


def model_changed():
    st.session_state["model_changed"] = True


def main():
    if len(st.session_state) == 0:
        st.session_state["dataset"] = None
        st.session_state["llm"] = None
        st.session_state["model_changed"] = True

    st.title("LLM Enem")
    st.markdown("Source code: [Github](https://github.com/viniciusarruda/llm-enem)")

    col1, col2 = st.columns(2)

    with col2:
        st.radio("Input source", ("Enem", "Custom"), horizontal=True, key="input_source")

        st.selectbox(
            "Model",
            CURRENT_MODELS,
            index=0,
            key="model",
            help="Choose the LLM to use to answer the questions.",
            on_change=model_changed,
        )

        provider, _ = parse_model(st.session_state["model"])
        st.text_input(
            {"openai": "OpenAI API KEY", "maritaca": "Maritaca API KEY", "deepseek": "DeepSeek API KEY"}[provider],
            type="password",
            key="api_key",
            on_change=model_changed,
        )

        if st.session_state["model_changed"]:
            set_llm()

        if st.session_state["input_source"] == "Enem":
            st.selectbox(
                "Dataset",
                DATASET_NAMES,
                index=DATASET_NAMES.index("2024 Zero-shot"),
                key="dataset_name",
                help="Exam year and prompt format. The few-shot approach considers three shots.",
                on_change=set_dataset,
            )
        else:
            st.selectbox(
                "Prompt Type",
                ("Zero-shot", "Few-shot", "Few-shot with Chain-of-Thought"),
                key="prompt_type",
                help="The few-shot approach considers three shots.",
            )

        if st.session_state["input_source"] == "Enem":
            if st.session_state["dataset"] == None:
                set_dataset()

            st.selectbox(
                "Area",
                [area for area in st.session_state["dataset"].keys()],
                key="selected_question_area",
            )
            st.selectbox(
                "Select question",
                [
                    question["id"]
                    for question in st.session_state["dataset"][st.session_state["selected_question_area"]].values()
                ],
                key="selected_question",
            )

        if st.button("Answer", disabled=st.session_state["model_changed"]):
            try:
                generate()
            except AuthenticationError:
                st.error("Incorrect API key provided.", icon="🚫")
                logger(observation="ERROR", content=traceback.format_exc())
            except LoadingModelError:
                st.warning(
                    "The selected model is loading, please wait a moment (~10 min) and try again.",
                    icon="🕑",
                )
                logger(observation="ERROR", content=traceback.format_exc())
            except DisabledEndpointError:
                st.error("The selected model is disabled.", icon="🚫")
                logger(observation="ERROR", content=traceback.format_exc())
            finally:
                log_filepath = logger.save()

            if ENABLE_DOWNLOAD_LOG:
                st.divider()
                with open(log_filepath, "r", encoding="utf-8") as f:
                    st.download_button(
                        label="Download Session Log",
                        data=f,
                        file_name=os.path.basename(log_filepath),
                        mime="text/plain",
                    )

    with col1:
        if st.session_state["input_source"] == "Enem":
            st.header(
                f"Enem {st.session_state.get('dataset_name', '2024 Zero-shot')}",
                help="ENEM 2022 questions come from the original dataset; 2023/2024 come from maritaca-ai/enem on Hugging Face, with figure descriptions inlined for text-only models.",
            )
            show_dataset()
        else:
            st.header("Custom input")
            st.text_area(
                "Header",
                placeholder="Type here the header of the question.",
                key="question_header",
            )
            st.text_area(
                "Statement",
                placeholder="Type here the statement of the question.",
                key="question_statement",
            )
            n_choices = 5  # st.number_input("Insert the number of choices", value=5, min_value=1)
            for i in range(n_choices):
                letter = chr(ord("A") + i)
                st.text_input(
                    f"{letter}.",
                    placeholder=f"Type here the choice {letter}.",
                    key=f"question_choice_{letter}",
                )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        logger(observation="ERROR", content=traceback.format_exc())
        logger.save()
        st.error("Internal Error! (if it persists, please contact viniciusferracoarruda@gmail.com)", icon="🚨")
