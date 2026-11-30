"""Agree-or-Ask (Algorithm 1 of the paper).
The Perception Module (a VLM) sees the image with a description prompt or a sub-question; the Reasoning Module (a text-only
LLM) sees the question, the options, the description(s) and the history, but not the image.
variant 'split' is AoA: sample 1 reads the strict description and sample 2 the type-aware one, in every draw. 'both' and
'switch' are the two other assignments of the descriptions compared in the paper: AoA-Both (both samples read both
descriptions in every draw) and AoA-Switch (as AoA in the first draw, as AoA-Both in all later draws, persistence rounds and
forced answers included)."""
import asyncio
import collections
import hashlib

from openai import AsyncOpenAI
from transformers import AutoTokenizer

from . import prompts as P
from .data import prepare_images
from .parsing import answer_key, forced_vote, parse_reply, subanswer_text

VARIANTS = ("split", "both", "switch")
THINKING = dict(temperature=0.6, top_p=0.95, top_k=20)        # Qwen3 thinking mode; budget 12,288 tokens, then 4,096 after a forced close


def seed_of(*xs):
    """seed fixed per item, decision draw and sample"""
    return int(hashlib.md5("|".join(map(str, xs)).encode()).hexdigest()[:7], 16)


class AgreeOrAsk:
    def __init__(self, vlm_url, llm_url, llm_name, variant="split", samples=2, rounds=3, max_questions=3, budget=12288,
                 continuation=4096, vlm_max_tokens=1024):
        assert variant in VARIANTS, variant
        self.variant = variant
        self.K, self.n, self.m = samples, rounds, max_questions
        self.budget, self.continuation, self.vlm_max_tokens = budget, continuation, vlm_max_tokens
        self.tok = AutoTokenizer.from_pretrained(llm_name)
        self.vlm = AsyncOpenAI(base_url=vlm_url, api_key="EMPTY", timeout=3600, max_retries=3)
        self.llm = AsyncOpenAI(base_url=llm_url, api_key="EMPTY", timeout=7200, max_retries=3)

    def chat(self, user):
        return self.tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                            enable_thinking=True)

    async def perceive(self, images, text):
        """Perception Module: greedy decoding"""
        content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}} for b in images]
        content.append({"type": "text", "text": text})
        r = await self.vlm.chat.completions.create(model="vlm", messages=[{"role": "user", "content": content}], temperature=0.0,
                                                   max_tokens=self.vlm_max_tokens)
        return (r.choices[0].message.content or "").strip()

    async def reason(self, prompt, seed):
        """Reasoning Module in thinking mode -> generated text (the thinking and the reply)"""
        d = THINKING
        kw = dict(model="llm", temperature=d["temperature"], top_p=d["top_p"], seed=seed, extra_body={"top_k": d["top_k"]})
        r = await self.llm.completions.create(prompt=prompt, max_tokens=self.budget, **kw)
        text, finish = r.choices[0].text, r.choices[0].finish_reason
        if "</think>" not in text:                 # the thinking is not closed within the budget: early-stop text, then continue
            text += P.EARLY_STOP
            r = await self.llm.completions.create(prompt=prompt + text, max_tokens=self.continuation, **kw)
            text, finish = text + r.choices[0].text, r.choices[0].finish_reason
        if finish == "length":                     # cut at a token cap with neither an answer nor a sub-question
            _, questions, answer = parse_reply(text)
            if answer is None and not questions:
                tail = "\n\nFinal Answer:"
                r = await self.llm.completions.create(prompt=prompt + text + tail, max_tokens=64, **kw)
                text = text + tail + r.choices[0].text
        return text

    async def solve(self, item):
        images = await asyncio.to_thread(prepare_images, item["images"])
        strict, typed = await asyncio.gather(self.perceive(images, P.STRICT), self.perceive(images, P.TYPE_AWARE))
        both = strict + P.SECOND + typed
        own = [strict, typed]

        def reading(j, draw):                      # description(s) read by sample j in draw `draw` (0-based)
            if self.variant == "both" or (self.variant == "switch" and draw >= 1):
                return both
            return own[j % 2]

        def context(caption, history):
            return dict(caption=caption, history=P.history_block(history), question=item["question"], options=item["options"])

        K, m, iid = self.K, self.m, item["id"]
        H, answered, log = [], [], []              # history; (key, answer) of every answer given in the loop; per-draw record
        calls = dict(reasoner=0, perception=2)
        pending, rounds, draw, final = None, 0, -1, None
        stopped = False
        while rounds < self.n and draw < 3 * self.n:          # at most n rounds query the Perception Module; at most 3n + 1 draws
            draw += 1
            ps = [self.chat(P.DECISION.format(**context(reading(j, draw), H), fmt=item["fmt"], k=m)) for j in range(K)]
            texts = await asyncio.gather(*[self.reason(ps[j], seed_of(iid, draw, j)) for j in range(K)])
            calls["reasoner"] += K
            parsed = [parse_reply(t) for t in texts]
            keys = [answer_key(a, item) if d == "ANSWER" and a is not None else None for d, _, a in parsed]
            votes = collections.Counter(k for k in keys if k is not None)
            answered += [(k, parsed[j][2]) for j, k in enumerate(keys) if k is not None]
            rec = dict(decisions=[d for d, _, _ in parsed], answers=[a for _, _, a in parsed], replies=[t.split("</think>")[-1] for t in texts])
            log.append(rec)
            if all(k is not None for k in keys) and len(votes) == 1:           # the samples agree
                if not H or keys[0] == pending:                                  # Stop
                    final, stopped = parsed[0][2], True
                    rec["action"] = "stop"
                    break
                pending = keys[0]                                                # Hold: persistence round, same evidence, new seeds
                rec["action"] = "hold"
                continue
            pending, rounds = None, rounds + 1                                   # Query
            rec["action"] = "query"
            lists = [qs[:m] for d, qs, _ in parsed if d == "ASK" and qs]
            S = []                                                               # Merge_m: round-robin, case-insensitive duplicates dropped
            for i in range(m):
                for ql in lists:
                    if i < len(ql) and len(S) < m and ql[i].lower() not in {s.lower() for s in S}:
                        S.append(ql[i])
            if not S and votes:                                                  # the samples answer but disagree: the Questioner
                candidates = ", ".join(sorted({a for d, _, a in parsed if d == "ANSWER" and a}))
                q = self.chat(P.QUESTIONER.format(**context(both, H), candidates=candidates, k=m))
                S = parse_reply(await self.reason(q, seed_of(iid, draw, "d")))[1][:m]
                calls["reasoner"] += 1
                rec["questioner"] = S
            if not S:
                continue
            subs = await asyncio.gather(*[self.perceive(images, P.SUBQUESTION.format(s=s)) for s in S])
            calls["perception"] += len(S)
            H += [(s, subanswer_text(x)) for s, x in zip(S, subs)]
            rec["sub_questions"] = S
        if not stopped:                                                          # forced answers and the forced vote
            ps = [self.chat(P.FORCED.format(**context(reading(j, draw), H), fmt=item["fmt"])) for j in range(K)]
            texts = await asyncio.gather(*[self.reason(ps[j], seed_of(iid, "final", j)) for j in range(K)])
            calls["reasoner"] += K
            forced = [parse_reply(t)[2] for t in texts]
            log.append(dict(action="forced", answers=forced, replies=[t.split("</think>")[-1] for t in texts]))
            final = forced_vote(answered + [(answer_key(a, item), a) for a in forced if a is not None])
        return dict(id=iid, answer=final, response=self._response(final, log, item), gold=item["gold"], category=item["category"],
                    descriptions=dict(strict=strict, type_aware=typed), history=H,
                    draws=[{k: v for k, v in r.items() if k != "replies"} for r in log], calls=calls)

    @staticmethod
    def _response(final, log, item):
        """visible reply of the sample whose answer became the final answer (its latest occurrence)"""
        if final is None:
            return ""
        key = answer_key(final, item)
        for rec in reversed(log):
            for a, reply in zip(rec["answers"], rec["replies"]):
                if a is not None and answer_key(a, item) == key and reply:
                    return reply.strip()
        return str(final)
