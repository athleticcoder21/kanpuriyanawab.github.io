"""Build the compact browser dataset for the 19-turn hardware trace explorer."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "analysis/runs/complete-trajectory-contract-02/trace.json"
OUTPUT = ROOT / "blog/posts/assets/shared_coding_agent/trace_walkthrough_data.json"


def make_payload(trace: dict) -> dict:
    turns = []
    for turn in trace["turns"]:
        request = turn["request"]
        response = turn["response"]
        calls = response.get("fixture_tool_calls") or []
        turns.append(
            {
                "turn": turn["turn_id"] + 1,
                "input_tokens": request.get("input_tokens"),
                "new_input_tokens": request.get("new_input_tokens"),
                "assigned_gap_s": request.get("gap_before_s", 0),
                "gap_provenance": request.get("gap_provenance"),
                "first_generated_s": response.get("first_generated_s"),
                "visible_s": response.get("visible_s"),
                "action_complete_s": response.get("action_complete_s"),
                "e2e_s": response.get("e2e_s"),
                "output_tokens": response.get("output_tokens"),
                "finish_reason": response.get("finish_reason"),
                "tool_names": [call.get("name") for call in calls if isinstance(call, dict)],
                "reasoning_preview": (response.get("fixture_reasoning") or "").strip()[:260],
                "content_preview": (response.get("fixture_content") or "").strip()[:260],
                "tool_args_preview": (
                    calls[0].get("arguments", "")[:260] if calls else ""
                ),
            }
        )
    return {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_revision": trace["source_revision"],
        "session_id": trace["source_sessions"][0]["session_id"],
        "task_id": trace["source_sessions"][0]["task_id"],
        "summary": trace["summary"],
        "turns": turns,
    }


def main() -> None:
    trace = json.loads(SOURCE.read_text())
    payload = make_payload(trace)
    OUTPUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(payload['turns'])} turns to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
