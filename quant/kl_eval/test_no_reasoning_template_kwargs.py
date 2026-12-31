"""Chats without reasoning can be packed with extra chat-template arguments (`--no-reasoning-template-kwargs`)."""
from __future__ import annotations

import io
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
                ids += [4] + self.encode(f"<t> {m.get('reasoning_content') or ''} </t> {m.get('content') or ''}") + [5]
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
        for bad in ("{}", "[]", "no_think", '{"tools": []}', '{"add_generation_prompt": true}'):
            with self.assertRaises(ValueError):
                pc.parse_template_kwargs(bad)
        argv = ["pack", "--corpus", "x", "--model", "x", "--out", "x", "--no-reasoning-template-kwargs", "{}"]
        with mock.patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pc.main()


if __name__ == "__main__":
    unittest.main()
