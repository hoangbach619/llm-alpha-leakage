# Model selection for the multi-model extension

Date of assessment: 2026-07-03. All claims below were checked against primary
sources (official model cards, technical reports, provider catalogues) and
adversarially re-verified; URLs are recorded in `configs/models.yaml` for the
selected subjects and inline here for the rejected ones.

## Selection criteria

A subject enters the benchmark only if it satisfies all four:

1. **Open weights** — downloadable, so the community can re-serve or self-host
   the exact artefact.
2. **≥ 27B parameters** (total, for mixture-of-experts models).
3. **A training-data cutoff documented in a primary source** — the vendor's
   model card or technical report must state the date. This is the deciding
   criterion: the entire experimental design keys the pre/post split to the
   cutoff, so an assumed or third-party cutoff would make the boundary — and
   therefore the finding — unauditable.
4. **Served by a configured provider** (Together AI, OpenRouter, or Groq's
   OpenAI-compatible endpoint) with JSON-mode support, so the identical
   protocol runs without self-hosting.

## Finding: the initially proposed candidates all fail criterion 3

The plan named Qwen 2.5 72B Instruct as the primary extension subject, with
Mistral Large 2, DeepSeek-V3 and Gemma 2 27B as alternatives. On inspection,
**none of the four has a vendor-documented training cutoff**:

| Model | Cutoff documentation | Evidence |
|---|---|---|
| Qwen 2.5 72B Instruct | **Undocumented.** Absent from the HF model card, the Qwen2.5 technical report (arXiv:2412.15115) and the Qwen blog. Third-party claims conflict by 8 months (October 2023 vs June 2024); maintainers declined to answer direct requests (QwenLM discussion #1093, open Nov 2024 to Apr 2025). | huggingface.co/Qwen/Qwen2.5-72B-Instruct; arxiv.org/abs/2412.15115; github.com/QwenLM/Qwen3/discussions/1093 |
| Mistral Large 2 (2407) | **Undocumented.** No cutoff in the HF card, the release announcement or docs.mistral.ai; Mistral's help centre confirms it does not disclose training-data details. Weights are also research-licence only. | help.mistral.ai/en/articles/347390; huggingface.co/mistralai/Mistral-Large-Instruct-2407 |
| DeepSeek-V3 | **Undocumented.** No cutoff in the HF card, the technical report (arXiv:2412.19437) or the release announcement. The circulating "July 2024" figure comes from a jailbroken chat-app system prompt, not a vendor statement. Additional hazard: hosted endpoints were silently repointed to the later V3-0324 checkpoint. | arxiv.org/abs/2412.19437; huggingface.co/deepseek-ai/DeepSeek-V3 |
| Gemma 2 27B | **Undocumented.** No cutoff in the HF card, the ai.google.dev model card or the technical report (arXiv:2408.00118). Google does publish cutoffs for later Gemma generations, so the omission is a real gap, not an indexing artefact. Also deprecated from Together serverless (2025-08-28). | ai.google.dev/gemma/docs/core/model_card_2; arxiv.org/abs/2408.00118 |

Running the protocol on any of these would mean choosing the pre/post
boundary ourselves from conflicting third-party claims — exactly the
unauditable step the benchmark exists to avoid. They are therefore excluded.
(A reader who accepts a third-party cutoff can still run them: add a registry
entry pointing `cutoff_source` at the third-party page and derive windows
with `scripts/make_model_config.py`; the harness itself is indifferent.)

## Verified alternatives with primary-explicit cutoffs

| Model | Documented cutoff | Source (verbatim quote verified) | Params | Licence | Availability |
|---|---|---|---|---|---|
| OpenAI gpt-oss-120b | June 2024 | Model card, §2.4 Pretraining: "Our model has a knowledge cutoff of June 2024." (OpenAI platform docs pin Jun 01, 2024) | 116.8B MoE, 5.1B active | Apache 2.0 | Together serverless $0.15/$0.60 per 1M; Groq (free-tier eligible); OpenRouter |
| Meta Llama 4 Scout | August 2024 | Model card: "The pretraining data has a cutoff of August 2024." | 109B MoE, 17B active | Llama 4 Community License | Together serverless $0.18/$0.59 per 1M; OpenRouter (Groq route deprecated, shutdown 2026-07-17) |
| AI2 OLMo 2 32B | Dec. 2023 | Model card: "Date cutoff: Dec. 2023." — and the full training corpus is public (OLMo-mix-1124, Dolmino-mix-1124), so the boundary is auditable from the corpus itself | 32.2B dense | Apache 2.0 | **Not served** by Together, OpenRouter (endpoints empty) or Groq as of 2026-07-03 |

Moonshot Kimi K2 was shortlisted but not fully assessed (the research pass
did not complete); it can be revisited if a further subject is wanted.

## Selection

**Subject 2 (primary extension): `gpt-oss-120b`.**
Primary-explicit cutoff, permissive licence, a lineage fully independent of
the existing Llama subject (OpenAI architecture and tokenizer, no Meta
ancestry), the cheapest and broadest serving (including Groq's free tier,
where `GROQ_API_KEY` is already configured), and JSON mode on every
provider. Its June 2024 cutoff sits six months after Llama 3.3's December
2023 cutoff, so the leakage discontinuity — if real — must move with the
model, which is the sharpest cross-model test available. One caveat is
honest: only ~5.1B parameters are active per token, so its memorisation
capacity may differ from dense 70B-class subjects; this is a finding to
report, not a reason to exclude.

**Subject 3 (second extension): `llama-4-scout`.**
Of the remaining verified candidates: OLMo 2 32B has the best documentation
but is not served by any configured provider (it would require self-hosting,
breaking protocol identity), and its cutoff duplicates the existing
subject's, which adds little to the cutoff-alignment design. Llama 4 Scout
has a primary-explicit August 2024 cutoff, is live on Together serverless,
and gives the benchmark a third distinct cutoff (Dec 2023 / Jun 2024 /
Aug 2024). Its caveat is lineage: it is a Meta model like the existing
subject (though a different architecture, tokenizer and 40T-token corpus),
so it is a weaker independence draw than gpt-oss-120b; it is registered as
the second, not the primary, extension for that reason. Serve it via
Together, not Groq (Groq's route is deprecated with shutdown 2026-07-17).

## Window derivation per subject

Windows are derived from each model's own documented cutoff by
`llm_leakage/windows.py` (rules documented there and regression-tested
against the registered Llama config) and frozen by
`scripts/make_model_config.py` into `configs/<key>.yaml`:

* the boundary is the **end of the documented cutoff month**;
* a **90-day buffer** each side is excluded as ambiguous;
* the **pre window** is the latest 24 monthly dates (15th of month) strictly
  before the buffer;
* the **post window** is every monthly date strictly after the buffer through
  **2026-04-15**, the last date whose 21-day forward return is realised in
  the shared frozen price snapshot — held identical across subjects so every
  model is scored against the same realised-price history.

Applied:

| Subject | Boundary | Buffer excluded | Pre window (24 dates) | Post window |
|---|---|---|---|---|
| llama-3.3-70b-versatile | 2023-12-31 | 2023-10-02 to 2024-03-30 | 2021-10-15 to 2023-09-15 | 2024-04-15 to 2026-04-15 (25 dates) |
| gpt-oss-120b | 2024-06-30 | 2024-04-01 to 2024-09-28 | 2022-04-15 to 2024-03-15 | 2024-10-15 to 2026-04-15 (19 dates) |
| llama-4-scout | 2024-08-31 | 2024-06-02 to 2024-11-29 | 2022-06-15 to 2024-05-15 | 2024-12-15 to 2026-04-15 (17 dates) |

The post windows shrink as the cutoff advances; that is inherent to
cutoff-aligned evaluation and is reported rather than padded.

## Status

The registry entries and window configs for both extension subjects are
committed. No inference has been run: the runs are gated on (a) an API key —
export `TOGETHER_API_KEY` (or `OPENROUTER_API_KEY`) for llama-4-scout;
gpt-oss-120b can use the already-configured `GROQ_API_KEY` free tier — and
(b) explicit cost approval after the 20-sample smoke test
(`scripts/run_model.py --smoke`), per the project's spending rule.
