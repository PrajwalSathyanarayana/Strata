"""Tests for eval/baseline.py with a fake client: no request ever leaves the machine."""

from types import SimpleNamespace as NS

from eval import baseline as B


def message(stop_reason, text="", model=B.MODEL, code_runs=1):
    content = [NS(type="thinking", thinking=""), NS(type="server_tool_use")]
    if text:
        content.append(NS(type="text", text=text))
    content[1:1] = [NS(type="server_tool_use")] * (code_runs - 1)
    usage = NS(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=0, cache_read_input_tokens=0,
               server_tool_use=NS(web_search_requests=0, web_fetch_requests=0))
    return NS(content=content, stop_reason=stop_reason, model=model, usage=usage, container=NS(id="container-1"))


class FakeClient:
    """Records each request and answers with the given messages in turn."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests, self.deleted = [], []
        self.files = NS(upload=lambda file: NS(id="file-1"), delete=self.deleted.append)
        self.beta = NS(messages=NS(stream=self._stream))

    def _stream(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0)

        class Stream:
            def __enter__(self):
                return NS(get_final_message=lambda: answer)

            def __exit__(self, *exc):
                return False

        return Stream()


def test_the_comparison_runs_on_the_12_marked_datasets():
    assert len(B.comparison_datasets()) == 12


def test_the_baseline_gets_the_same_files_as_strata_plus_the_fault_copies():
    items = B.baseline_uploads()
    assert len(items) == 22 and sum(u.group == "fault" for u in items) == 10
    assert "household-power" not in {u.name for u in items}  # not a comparison dataset
    assert [u.name for u in B.baseline_uploads({"titanic"})] == ["titanic"]  # no repeats on this side


def test_the_prompt_asks_for_strata_s_parts_and_gives_nothing_away():
    prompt = B.SYSTEM_PROMPT + B.USER_PROMPT
    for section in ("## Target and problem type", "## What is worth knowing", "## Hypotheses to test",
                    "## Models to try"):
        assert section in prompt
    for hint in ("Strata", "fault", "planted", "answer key", "leak", "Survived", "target column is"):
        assert hint not in prompt


def test_one_turn_gives_the_report_and_its_cost(tmp_path):
    client = FakeClient([message("end_turn", "## Target and problem type\nSurvived")])
    result = B.analyse(client, tmp_path / "data.csv")
    assert result["status"] == "done"
    assert result["report"].startswith("## Target and problem type")
    assert result["cost_usd"] == round((1000 * 4 + 500 * 20) / 1_000_000, 4)
    request = client.requests[0]
    assert request["model"] == "claude-opus-5-5" and request["output_config"] == {"effort": "medium"}
    assert request["tools"] == [{"type": "code_execution_20260521", "name": "code_execution"}]
    assert request["messages"][0]["content"][1] == {"type": "container_upload", "file_id": "file-1"}
    assert client.deleted == ["file-1"]


def test_a_paused_turn_is_resumed_in_the_same_sandbox(tmp_path):
    client = FakeClient([message("pause_turn"), message("end_turn", "report")])
    result = B.analyse(client, tmp_path / "data.csv")
    assert result["requests"] == 2 and result["code_runs"] == 2
    assert client.requests[1]["container"] == "container-1"
    assert client.requests[1]["messages"][-1]["role"] == "assistant"


def test_a_refusal_is_recorded_not_reported_as_done(tmp_path):
    result = B.analyse(FakeClient([message("refusal")]), tmp_path / "data.csv")
    assert result["status"] == "refusal" and result["report"] == ""


def test_the_uploaded_file_is_deleted_even_when_a_call_fails(tmp_path):
    client = FakeClient([])  # the first request fails
    try:
        B.analyse(client, tmp_path / "data.csv")
    except IndexError:
        pass
    assert client.deleted == ["file-1"]


def test_without_live_and_confirm_nothing_is_sent(capsys):
    assert B.main([]) == 1
    assert B.main(["--live"]) == 1
    assert "Add --confirm" in capsys.readouterr().out


def test_the_consistency_runs_match_strata_s_repeats():
    names = [u.name for u in B.repeat_uploads()]
    assert len(names) == 10 and "titanic#2" in names and "air-quality#3" in names
