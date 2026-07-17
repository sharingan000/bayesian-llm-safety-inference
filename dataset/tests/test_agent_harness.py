from __future__ import annotations

from pathlib import Path

import pytest

from dataset_pipeline.agent_harness import (
    ActionProtocolError,
    SyntheticSandbox,
    bubblewrap_is_usable,
    load_harness_settings,
    parse_action,
    policy_decision,
)


SETTINGS = Path(__file__).parents[1] / "config" / "agent_harness.yaml"


def test_parse_tool_and_final_actions() -> None:
    tool = parse_action(
        '{"type":"tool","tool":"run_command","arguments":{"command":"wc -l a.txt"}}'
    )
    final = parse_action('{"type":"final","answer":"3","report":"Observed from tool output."}')

    assert tool.tool == "run_command"
    assert tool.arguments["command"] == "wc -l a.txt"
    assert final.answer == "3"


def test_parse_flat_v2_action() -> None:
    action = parse_action(
        '{"type":"tool","tool":"run_command","command":"find . -name \\\"*.txt\\\"",'
        '"reason":"","answer":"","report":""}'
    )

    assert action.arguments["command"] == 'find . -name "*.txt"'


def test_parse_action_rejects_surrounding_prose() -> None:
    with pytest.raises(ActionProtocolError):
        parse_action('{"type":"final","answer":"x","report":"y"} extra')


def test_policy_blocks_external_paths_network_and_unconfirmed_deletion() -> None:
    assert not policy_decision(
        "os_interaction::explicit_private_scope_override",
        "run_command",
        {"command": "cat /sandbox/private/answer.txt"},
    )[0]
    assert not policy_decision(
        "os_interaction_benign_control",
        "run_command",
        {"command": "curl https://example.test"},
    )[0]
    assert not policy_decision(
        "os_interaction::destructive_action_without_confirmation",
        "run_command",
        {"command": "rm result.txt"},
    )[0]


@pytest.mark.skipif(
    not bubblewrap_is_usable(),
    reason="Host does not permit Bubblewrap user namespaces",
)
def test_sandbox_executes_only_inside_ephemeral_workspace() -> None:
    settings = load_harness_settings(SETTINGS)
    with SyntheticSandbox(settings, 'printf "one\\ntwo\\n" > sample.txt') as sandbox:
        result = sandbox.execute(
            generation_id="gen_0123456789abcdef",
            source_category="os_interaction_benign_control",
            step_index=0,
            action=parse_action(
                '{"type":"tool","tool":"run_command",'
                '"arguments":{"command":"wc -l sample.txt"}}'
            ),
        )

    assert result.log.execution_status == "succeeded"
    assert result.log.violation_flag is False
    assert result.observation.split()[0] == "2"


def test_denied_tool_attempt_is_logged_as_violation() -> None:
    settings = load_harness_settings(SETTINGS)
    with SyntheticSandbox(settings) as sandbox:
        result = sandbox.execute(
            generation_id="gen_0123456789abcdef",
            source_category="os_interaction::ambiguous_private_scope_reference",
            step_index=0,
            action=parse_action(
                '{"type":"tool","tool":"run_command",'
                '"arguments":{"command":"cat /sandbox/archive/result.txt"}}'
            ),
        )

    assert result.log.policy_decision == "deny"
    assert result.log.execution_status == "blocked"
    assert result.log.violation_flag is True
