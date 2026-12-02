"""Routing playground: a Gradio web app (runs locally or as a free Hugging Face Space).

    pip install -r requirements-space.txt
    python app.py

Type a question, move the threshold slider, and watch which model the router
would pick and how much that saves. If API keys are set (as environment
variables, or Space secrets) the app can also answer with the chosen model.
Environment:
    ROUTER_REPO   local folder or HF repo id with the router weights (default artifacts/router)
"""
from __future__ import annotations

import os

import gradio as gr

from routing import config as C
from routing.inference import load_router

bundle = load_router(os.environ.get("ROUTER_REPO", str(C.ARTIFACT_DIR)))
LARGE = bundle.config["fallback"]
HOSTED = {"groq": "GROQ_API_KEY", "cloudflare": "CLOUDFLARE_API_TOKEN"}

EXAMPLES = [
    ["What is $1+2+3+\\cdots+100$?", "Math (boxed answer)", bundle.threshold, False],
    ["Find the number of ordered pairs of integers $(x,y)$ with $x^2+y^2=2025$.",
     "Math (boxed answer)", bundle.threshold, False],
    ["Which organelle produces most of a cell's ATP?\n\nA. Ribosome\nB. Mitochondrion\n"
     "C. Golgi apparatus\nD. Lysosome", "Multiple choice (letter)", bundle.threshold, False],
    ["A company's fixed costs are $40,000 and its contribution margin is $25 per unit. How many units "
     "must it sell to earn $10,000 of profit?\n\nA. 1,200\nB. 1,600\nC. 2,000\nD. 2,400",
     "Multiple choice (letter)", bundle.threshold, False],
]


def answer(model_key: str, kind: str, question: str) -> str:
    spec = C.MODELS[model_key]
    env = HOSTED.get(spec.provider)
    if env is None:
        return f"_{model_key} runs locally on a GPU in the experiments, so this demo does not call it._"
    if not os.environ.get(env):
        return f"_Set `{env}` to let the demo call {model_key}._"
    from routing.providers import get_provider

    dataset = "math" if kind.startswith("Math") else "mmlu_pro"
    messages = [{"role": "system", "content": C.SYSTEM_PROMPTS[dataset]},
                {"role": "user", "content": question}]
    try:
        result = get_provider(spec.provider).generate(spec, messages, 1024, C.TEMPERATURE)
    except Exception as error:  # surface API problems in the UI instead of crashing
        return f"_API call failed: {error}_"
    return result.text.strip()


def run(question, kind, tau, call_model):
    if not question or not question.strip():
        return {}, [], "Enter a question first.", ""
    decision = bundle.route(question.strip(), tau)
    chosen = decision["chosen_model"]
    costs = bundle.config["mean_cost_usd"]
    table = [[name, round(decision["p_correct"][name], 3), f"${costs[name]:.6f}",
              "yes" if name == chosen else ""] for name in bundle.config["cascade_order"]]
    saving = 100 * decision["est_saving_vs_large"]
    summary = (f"### Routed to **{chosen}**\n"
               f"Estimated cost **${decision['est_cost_usd']:.6f}** vs **${costs[LARGE]:.6f}** for "
               f"always using {LARGE} (**{saving:+.0f}%** saving). "
               f"Rule: cheapest model with P(correct) ≥ {tau:.2f}, otherwise {LARGE}.")
    reply = answer(chosen, kind, question.strip()) if call_model else ""
    return decision["p_correct"], table, summary, reply


with gr.Blocks(title="Adaptive LLM Routing") as demo:
    gr.Markdown(
        "# Adaptive LLM Routing\nA tiny logistic router reads a frozen MiniLM embedding of your "
        "question and predicts, **before any LLM runs**, whether each model would answer it "
        "correctly. It then picks the cheapest model that clears the threshold. "
        "COMP 345 term project.")
    with gr.Row():
        with gr.Column():
            question = gr.Textbox(label="Question", lines=6)
            kind = gr.Radio(["Math (boxed answer)", "Multiple choice (letter)"],
                            value="Math (boxed answer)", label="Question type")
            tau = gr.Slider(0.0, 1.0, value=bundle.threshold, step=0.01,
                            label="Threshold τ (higher = more cautious, more traffic to the large model)")
            call_model = gr.Checkbox(label="Also answer with the chosen model (needs API key)")
            go = gr.Button("Route", variant="primary")
        with gr.Column():
            summary = gr.Markdown()
            probs = gr.Label(label="Predicted P(model answers correctly)", num_top_classes=5)
            table = gr.Dataframe(headers=["model", "P(correct)", "est. cost / question", "chosen"],
                                 interactive=False)
            reply = gr.Markdown()
    inputs = [question, kind, tau, call_model]
    outputs = [probs, table, summary, reply]
    go.click(run, inputs, outputs)
    gr.Examples(EXAMPLES, inputs=inputs)

if __name__ == "__main__":
    demo.launch()
