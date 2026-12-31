"""Chats without reasoning can be packed with extra chat-template arguments (`--no-reasoning-template-kwargs`)."""
from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from quant.kl_eval import pack_corpus as pc
from quant.kl_eval.test_kl_eval import FakeChatTokenizer

NO_THINK = {"effort": "none"}


class EffortTokenizer(FakeChatTokenizer):
    """Template that announces a reasoning level (default: high) and wraps every answer in a think block."""

    def __init__(self) -> None:
        super().__init__()
        self.efforts: list[str] = []

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False,
                            return_dict=False, effort="high"):
        self.efforts.append(effort)
        ids = [1] + self.encode(f"effort:{effort}")
        for m in messages:
            if m["role"] == "assistant":
                rtxt = m.get("reasoning_content") or m.get("reasoning") or ""
                ids += [4] + self.encode(f"<t> {rtxt} </t> {m.get('content') or ''}") + [5]
            else:
                ids += [3] + self.encode(str(m.get("content") or "")) + [5]
        if add_generation_prompt:
            ids += [4] + self.encode("<t> </t>" if effort == "none" else "<t>")
        return ids


def _chat(i: int, reasoning: str | None) -> dict:
    answer = {"role": "assistant", "content": f"answer{i} " + " ".join(f"a{i}_{k}" for k in range(20))}
    if reasoning is not None:
        answer["reasoning_content"] = reasoning
    return {"id": f"c{i}", "tier": "public", "domain": "code", "format": "chat",
            "messages": [{"role": "user", "content": f"question{i}"}, answer]}


def _text(i: int) -> dict:
    return {"id": f"t{i}", "tier": "public", "domain": "prose", "format": "text",
            "text": " ".join(f"w{i}_{k}" for k in range(50))}


RECORDS = [_chat(0, None), _chat(1, "because one"), _chat(2, "  "), _text(3)]


def _pack(**kw):
    tok = EffortTokenizer()
    arrs, stats = pc.pack_standard_slice(RECORDS, tok, eos_id=2, seq_len=128, rows_per_domain_tier=4, **kw)
    return tok, arrs, stats


def _words(tok, ids) -> list[str]:
    names = {v: k for k, v in tok._vocab.items()}
    return [names[int(i)] for i in ids]


class TestNoReasoningTemplateKwargs(unittest.TestCase):
    def test_default_passes_nothing_and_changes_nothing(self) -> None:
        tok, base, _ = _pack()
        self.assertEqual(set(tok.efforts), {"high"})
        # A template that knows no extra argument would raise if the default passed one.
        plain = FakeChatTokenizer()
        pc.pack_standard_slice(RECORDS, plain, eos_id=2, seq_len=128, rows_per_domain_tier=4)
        for off in (None, {}):
            _, arrs, _ = _pack(no_reasoning_template_kwargs=off)
            for key in base:
                self.assertEqual(base[key].tobytes(), arrs[key].tobytes(), key)

    def test_only_chats_without_reasoning_change(self) -> None:
        base_tok, base, _ = _pack()
        tok, arrs, stats = _pack(no_reasoning_template_kwargs=NO_THINK)
        self.assertEqual(stats["chat_template_fallbacks"], 0)
        level = {tok._id("effort:high"): "high", tok._id("effort:none"): "none"}
        self.assertEqual([level.get(int(r[1])) for r in arrs["ids"]], ["none", "high", "none", None])
        for row in (1, 3):  # the chat with reasoning and the raw text
            self.assertTrue(np.array_equal(base["score_mask"][row], arrs["score_mask"][row]))
            self.assertEqual(_words(base_tok, base["ids"][row]), _words(tok, arrs["ids"][row]))

    def test_end_of_empty_reasoning_block_belongs_to_the_prompt(self) -> None:
        for kw, scored in ((None, True), (NO_THINK, False)):
            tok, arrs, _ = _pack(no_reasoning_template_kwargs=kw)
            pos = int(np.flatnonzero(arrs["ids"][0] == tok._id("</t>"))[0])
            self.assertEqual(bool(arrs["score_mask"][0, pos - 1]), scored)
            self.assertTrue(bool(arrs["score_mask"][0, pos]))  # the answer itself is always scored

    def test_choice_is_made_once_per_conversation(self) -> None:
        late = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": "q2"}, {"role": "assistant", "content": "b", "reasoning_content": "r"}]
        self.assertIsNone(pc._chat_template_kwargs(late, NO_THINK))
        self.assertEqual(pc._chat_template_kwargs(late[:2], NO_THINK), NO_THINK)
        inline = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>r</think>a"}]
        self.assertIsNone(pc._chat_template_kwargs(inline, NO_THINK))
        tok = EffortTokenizer()
        pc._render_chat_detailed(tok, late, None, 128, no_reasoning_template_kwargs=NO_THINK)
        self.assertEqual(set(tok.efforts), {"high"})

    def test_long_chats_use_the_same_rule(self) -> None:
        rec = _chat(0, None)
        rec["messages"][1]["content"] = " ".join(f"x{k}" for k in range(200))
        tok = EffortTokenizer()
        pc.pack_long_32k_slice([rec], tok, long_seq=128, no_reasoning_template_kwargs=NO_THINK)
        self.assertEqual(set(tok.efforts), {"none"})

    def test_cli_argument_is_a_json_object_without_reserved_names(self) -> None:
        self.assertIsNone(pc.parse_template_kwargs(None))
        self.assertEqual(pc.parse_template_kwargs('{"reasoning_effort": "no_think"}'), {"reasoning_effort": "no_think"})
        for bad in ("{}", "[]", "no_think"):
            with self.assertRaises(ValueError):
                pc.parse_template_kwargs(bad)
        reserved_names = (
            "tokenize",
            "add_generation_prompt",
            "return_dict",
            "tools",
            "conversation",
            "chat_template",
            "continue_final_message",
            "return_tensors",
            "truncation",
            "max_length",
            "padding",
            "return_assistant_tokens_mask",
            "tokenizer_kwargs",
            "documents",
        )
        for key in reserved_names:
            with self.subTest(reserved_key=key):
                with self.assertRaises(ValueError):
                    pc.parse_template_kwargs(json.dumps({key: True}))
                with self.assertRaises(ValueError):
                    pc.parse_template_kwargs(json.dumps({"reasoning_effort": "no_think", key: True}))
        argv = ["pack", "--corpus", "x", "--model", "x", "--out", "x", "--no-reasoning-template-kwargs", "{}"]
        with mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pc.main()

    def test_apply_chat_never_allows_core_or_reserved_kwarg_override(self) -> None:
        class RecordingTokenizer(FakeChatTokenizer):
            def __init__(self, fail_first: bool = False) -> None:
                super().__init__()
                self.calls: list[dict] = []
                self._fail_first = fail_first

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append(dict(kwargs))
                if self._fail_first and len(self.calls) == 1:
                    raise RuntimeError("force fallback")
                return [1, 2, 3]

        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        hostile = {
            "tokenize": False,
            "add_generation_prompt": True,
            "return_dict": True,
            "tools": [{"name": "injected"}],
            "conversation": [{"role": "user", "content": "override"}],
            "chat_template": "override",
            "continue_final_message": True,
            "return_tensors": "pt",
            "truncation": True,
            "max_length": 4,
            "padding": True,
            "return_assistant_tokens_mask": True,
            "tokenizer_kwargs": {"add_special_tokens": False},
            "documents": [{"title": "doc"}],
            "effort": "none",
        }
        tok = RecordingTokenizer()
        pc._apply_chat(tok, msgs, tools=None, add_gen=False, template_kwargs=hostile)
        self.assertEqual(
            tok.calls[-1],
            {"tokenize": True, "add_generation_prompt": False, "return_dict": False, "effort": "none"},
        )

        real_tools = [{"type": "function", "function": {"name": "ping"}}]
        pc._apply_chat(tok, msgs, tools=real_tools, add_gen=True, template_kwargs=hostile)
        self.assertEqual(
            tok.calls[-1],
            {
                "tokenize": True,
                "add_generation_prompt": True,
                "return_dict": False,
                "tools": real_tools,
                "effort": "none",
            },
        )

        fb_tok = RecordingTokenizer(fail_first=True)
        fb_count = [0]
        pc._apply_chat(
            fb_tok,
            msgs,
            tools=real_tools,
            add_gen=False,
            fallback_counter=fb_count,
            template_kwargs=hostile,
        )
        self.assertEqual(fb_count, [1])
        self.assertEqual(len(fb_tok.calls), 2)
        self.assertEqual(
            fb_tok.calls[-1],
            {"tokenize": True, "add_generation_prompt": False, "return_dict": False, "effort": "none"},
        )

    def test_trimmed_reasoning_turn_recomputes_template_kwargs(self) -> None:
        short_ans = "answer " + " ".join(f"w{k}" for k in range(18))
        long_reasoned = " ".join(f"late{k}" for k in range(90))
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": short_ans},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": long_reasoned, "reasoning_content": "late reasoning"},
        ]
        tok = EffortTokenizer()
        res = pc._render_chat_detailed(
            tok, msgs, None, max_seq=64, allow_turn_drop=True, no_reasoning_template_kwargs=NO_THINK
        )
        self.assertIsNotNone(res)
        full_ids, tok_is_asst, _tok_is_fork, dropped = res
        self.assertTrue(dropped)
        self.assertEqual(full_ids[1], tok._id("effort:none"))
        # Final full render plus pref_before and pref_after all used effort="none".
        self.assertEqual(tok.efforts[-3:], ["none", "none", "none"])
        self.assertTrue(any(tok_is_asst))
        end_think = full_ids.index(tok._id("</t>"))
        self.assertFalse(tok_is_asst[end_think])
        self.assertTrue(tok_is_asst[end_think + 1])

        # Conversely, dropping a later non-reasoning turn must keep reasoning enabled if an earlier turn has reasoning.
        msgs_early_reason = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": short_ans, "reasoning_content": "early reasoning"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": long_reasoned},
        ]
        tok2 = EffortTokenizer()
        res2 = pc._render_chat_detailed(
            tok2, msgs_early_reason, None, max_seq=64, allow_turn_drop=True, no_reasoning_template_kwargs=NO_THINK
        )
        self.assertIsNotNone(res2)
        self.assertTrue(res2[3])
        self.assertEqual(res2[0][1], tok2._id("effort:high"))
        self.assertEqual(set(tok2.efforts), {"high"})

    def test_reasoning_field_matches_reasoning_content(self) -> None:
        with_reasoning = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a " + " ".join(f"x{k}" for k in range(20)), "reasoning": "step one"},
        ]
        blank_reasoning = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a " + " ".join(f"y{k}" for k in range(20)), "reasoning": " \n\t "},
        ]
        self.assertIsNone(pc._chat_template_kwargs(with_reasoning, NO_THINK))
        self.assertEqual(pc._chat_template_kwargs(blank_reasoning, NO_THINK), NO_THINK)

        tok = EffortTokenizer()
        res_r = pc._render_chat_detailed(tok, with_reasoning, None, 128, no_reasoning_template_kwargs=NO_THINK)
        self.assertIsNotNone(res_r)
        self.assertEqual(res_r[0][1], tok._id("effort:high"))

        tok_b = EffortTokenizer()
        res_b = pc._render_chat_detailed(tok_b, blank_reasoning, None, 128, no_reasoning_template_kwargs=NO_THINK)
        self.assertIsNotNone(res_b)
        self.assertEqual(res_b[0][1], tok_b._id("effort:none"))

    def test_empty_and_whitespace_think_tags_are_not_reasoning(self) -> None:
        for empty_content in (
            "<think></think>answer",
            "<think>   \n\t  </think>answer",
            "<think></think>\n<think>  </think>answer",
            "<think>   ",
        ):
            with self.subTest(empty_content=empty_content):
                msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": empty_content}]
                self.assertEqual(pc._chat_template_kwargs(msgs, NO_THINK), NO_THINK)

        for non_empty_content in (
            "<think>r</think>answer",
            "<think>\n step 1 \n</think>\nanswer",
            "<think></think><think>step 2</think>answer",
            "<think>unclosed reasoning",
        ):
            with self.subTest(non_empty_content=non_empty_content):
                msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": non_empty_content}]
                self.assertIsNone(pc._chat_template_kwargs(msgs, NO_THINK))

        user_mentions_think = [
            {"role": "user", "content": "Explain <think>tags</think>"},
            {"role": "assistant", "content": "<think>  \n </think>answer"},
        ]
        self.assertEqual(pc._chat_template_kwargs(user_mentions_think, NO_THINK), NO_THINK)

        rec = {
            "id": "empty_think",
            "tier": "public",
            "domain": "code",
            "format": "chat",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "<think>  \n </think> " + " ".join(f"z{k}" for k in range(20))},
            ],
        }
        tok = EffortTokenizer()
        arrs, stats = pc.pack_standard_slice(
            [rec], tok, eos_id=2, seq_len=128, rows_per_domain_tier=1, no_reasoning_template_kwargs=NO_THINK
        )
        self.assertEqual(stats["chat_template_fallbacks"], 0)
        self.assertEqual(int(arrs["ids"][0, 1]), tok._id("effort:none"))


if __name__ == "__main__":
    unittest.main()
