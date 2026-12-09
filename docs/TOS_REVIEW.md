# Provider terms review: publishing model outputs

Reviewed 2026-11-17 from each provider's public legal pages and docs (no accounts used). This is a
research summary to support a maintainer decision, **not legal advice**. Re-check before launch and
whenever a provider updates its terms.

## Summary

| Provider | Rating | What matters for this project |
|---|---|---|
| **xAI** | **RED** | Outputs are yours, but the enterprise terms (updated 2026-10-27) say you must not use outputs to train AI systems *or permit any third party to*. Under CC BY 4.0 anyone may train on the data, so the two conflict directly. The acceptable use policy also bars helping anyone, "directly or indirectly", build competing models, and bars harvesting outputs. |
| **OpenAI** | **YELLOW** | Outputs are yours. The new usage policies (effective 2026-11-20) explicitly allow evaluation and benchmarking. But they also bar supplying training signals (including scores and rankings) for competing models, which matters if judge scores are published openly. The sharing and publication policy asks that each output be reviewed by a person before it is shared, attributed, and clearly labeled AI-generated. Reviewing every raw answer by hand does not fit an unedited monthly dump. |
| **Anthropic** | **YELLOW** | Outputs are yours. The commercial terms bar training competing models and supporting a third party's attempt to. The usage policy bars using outputs to train models without permission. Users must be told that factual claims need checking. Benchmarks are not restricted. |
| **OpenRouter** | **YELLOW** | Each model's own terms pass through. A clause against using scripts to scrape or copy the services is ambiguous for an API client. Red-teaming (jailbreaks, adversarial prompts) needs written approval. Keep prompt logging off. |
| **Google (Gemini API)** | **YELLOW (low)** | Google does not claim ownership of outputs. The terms bar using the service to build competing models, and bar presenting content as solely human-made. A base API terms clause on redistributing API content is ambiguous but low risk for generated output. **Use a billed key**: on the free tier, content may be used to improve products and read by human reviewers. Do not enable Search grounding, whose results cannot be stored or redistributed. |
| **Mistral** | **GREEN** | Outputs are yours and assigned. No benchmark restriction; the competing-model clause covers image outputs only. Don't imply outputs are human-made. Check the console's data-training toggle. |
| **DeepSeek** | **GREEN** (data caveat) | Outputs are assigned to you, and the terms expressly allow any use, including training other models. End users must be told outputs are AI-generated and may contain errors. PRC law governs, and data is stored in the PRC. |
| **Meta Llama 4** | **GREEN** | The license does not restrict publishing outputs. The acceptable use policy bars presenting outputs as human-written. Host terms also apply. **Muse Wonder** (the current registry flagship) has separate terms that were **not reviewed**. |

## The main issue: CC BY 4.0 versus "no training on outputs"

CC BY 4.0 does not allow extra restrictions on recipients (§2(a)(5)(B)), so a CC BY release lets anyone
train on the data. CC BY also grants only rights the licensor holds, and AI outputs may not be
copyrightable at all. That conflicts with xAI's terms head-on, and partly with Anthropic's and OpenAI's.

Options for the maintainers:

1. **(Recommended to evaluate first.)** License the project's own work (questions, scores, scoring rules,
   metadata, code) under CC BY 4.0. Publish raw model outputs "as is, subject to each provider's terms",
   with a notice instead of a CC grant.
2. Split per vendor: CC BY for DeepSeek, Mistral, and Llama outputs; notice-only for xAI, Anthropic, and
   OpenAI outputs.
3. Ask xAI, Anthropic, and OpenAI for written permission.

Get counsel's view on this before public launch. Until then, `DATA_LICENSE` keeps CC BY 4.0 as specified,
with a note that it grants no rights the project does not hold.

## Changes made in this repository because of the review

- Every answer on the site is labeled "AI-generated · unverified". The footer says answers are not
  fact-checked (covers OpenAI, Anthropic, DeepSeek, Google, and Meta labeling and disclosure terms).
- The OpenRouter entry sets `data_collection: deny`, and the Llama entry pins its host.
- The README says to use a billed Gemini key.
- Questions are leading but not jailbreaks or policy-violation attempts. That matters for OpenAI's
  unsolicited-safety-testing clause, Anthropic's anti-jailbreak clause, and OpenRouter's red-teaming
  clause. Whether leading framings count as "adversarial prompts" under OpenRouter's terms is not settled.

## Open items

- xAI: dated snapshot ids; the scope of its "unauthorized automated access" clause.
- OpenAI: whether its new intermediary rule affects OpenAI models served through OpenRouter (not used
  here: OpenAI is called directly).
- Muse Wonder (Meta) terms, and the terms of OpenRouter's upstream hosts.
- DeepSeek's parent terms of use, and whether API data is used for training.
- Mistral's default training setting for the API.
- `ledger watch` (added 2026-12-08) calls Claude through Claude Code on a person's own Pro or Max plan. Those
  answers come under Anthropic's consumer terms, not the commercial API terms reviewed above, and were not
  reviewed. Watch output is gitignored and private by default; review the consumer terms (including whether chats
  may be used for training under the account's settings) before publishing any of it. Only the official CLI is
  called; its login is never reused by this code.

## Sources

- OpenAI: https://openai.com/policies/services-agreement/ · https://openai.com/policies/usage-policies/ · https://openai.com/policies/sharing-publication-policy/
- Anthropic: https://www.anthropic.com/legal/commercial-terms · https://www.anthropic.com/legal/aup
- xAI: https://x.ai/legal/terms-of-service-enterprise · https://x.ai/legal/acceptable-use-policy
- Google: https://aistudio.google.com/docs/terms · https://developers.google.com/terms · https://policies.google.com/terms/generative-ai/use-policy
- Meta: https://dev.meta.ai/llama/llama4/license/ · https://dev.meta.ai/llama/llama4/use-policy/
- Mistral: https://legal.mistral.ai/terms/commercial-terms-of-service · https://legal.mistral.ai/terms/usage-policy
- DeepSeek: https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html · https://cdn.deepseek.com/policies/en-US/deepseek-privacy-policy.html
- OpenRouter: https://openrouter.ai/terms · https://openrouter.ai/docs/guides/routing/provider-selection
- CC BY 4.0 legal code: https://creativecommons.org/licenses/by/4.0/legalcode.en

## Sampling parameters (from the same review)

Temperature can only be held fixed for Grok (honored up to 1), Mistral, and Llama. Claude rejects a
non-default temperature, the OpenAI flagship cannot take one, and Gemini 4 and DeepSeek (in thinking mode)
silently ignore it. The registry therefore omits temperature for those models, and every record states
what was sent. See METHODOLOGY.md §Known limitations.
