"""Delegation providers receive the child's capability requirements (toolsets, images, structured output, role)
without raw image data or the output schema, computed by the same rule child construction uses."""

import json
from types import SimpleNamespace

from agent.delegation_provider import RESERVED_TASK_PARAMETERS, DelegationProvider, RouteContext
from agent.subagents.routes import TaskRoute, _route_one


class RecordingProvider(DelegationProvider):
    name = "recording"

    def __init__(self):
        self.task = None

    def route_task(self, task, config):
        self.task = task
        return {"model": "gpt-6-luna"}


class ContextProvider(RecordingProvider):
    def route_task(self, task, config, context=None):
        self.task, self.context = task, context
        return {"model": "gpt-6-luna"}


def test_requirements_is_a_reserved_task_parameter():
    assert "requirements" in RESERVED_TASK_PARAMETERS


def test_route_receives_capabilities_without_image_or_schema_contents():
    provider = RecordingProvider()
    route = _route_one(provider, {}, 2, {
        "goal": "Describe screenshot", "context": "A test screen",
        "toolsets": ["terminal", "browser"],
        "images": ["data:image/png;base64,cHJpdmF0ZQ=="],
        "output_schema": {"secret": "not-for-router"},
        "role": "leaf",
    }, {}, None)

    assert route["model"] == "gpt-6-luna"
    assert provider.task == {
        "goal": "Describe screenshot", "context": "A test screen", "index": 2,
        "requirements": {
            "toolsets": ["terminal", "browser"], "has_images": True, "structured_output": True, "role": "leaf",
        },
    }


def test_route_receives_empty_requirements_for_text_only_task():
    provider = RecordingProvider()
    _route_one(provider, {}, 0, {"goal": "Summarize"}, {}, None)
    assert provider.task["requirements"] == {
        "toolsets": [], "has_images": False, "structured_output": False, "role": None,
    }


def test_route_context_is_still_passed_beside_requirements():
    provider = ContextProvider()
    ctx = RouteContext("telegram", owner_chat=True)
    _route_one(provider, {}, 0, {"goal": "Summarize", "role": "leaf"}, {}, ctx)
    assert provider.context is ctx
    assert provider.task["requirements"]["role"] == "leaf"


def _capture(monkeypatch, provider):
    """Stop delegate_task right after routing, recording what the provider saw."""
    from agent.subagents import spawn
    from agent.subagents.routes import _route_one as route_one

    seen = {}

    def capture_routes(tasks, config, credentials_cfg, agent):
        seen["tasks"], seen["credentials_cfg"] = tasks, credentials_cfg
        if credentials_cfg is None:
            for i, task in enumerate(tasks):
                route_one(provider, {}, i, task, config, None)
        return [TaskRoute({}, {}, error="intentional test stop")], None

    monkeypatch.setattr(spawn, "_routes_for", capture_routes)
    return seen


def test_route_uses_normalized_inputs_and_the_childs_effective_tools(monkeypatch):
    from agent.subagents import spawn

    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: False)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    parent = SimpleNamespace(enabled_toolsets=["terminal", "browser"], disabled_toolsets=["browser"])
    provider = RecordingProvider()
    _capture(monkeypatch, provider)

    result = spawn.delegate_task(
        goal="Describe screenshot", output_schema=schema,
        images=["data:image/png;base64,cHJpdmF0ZQ=="], parent_agent=parent,
    )

    assert "intentional test stop" in json.loads(result)["error"]
    assert provider.task["requirements"] == {
        "toolsets": ["terminal"], "has_images": True, "structured_output": True, "role": "leaf",
    }
    assert "images" not in provider.task and "output_schema" not in provider.task
    assert "cHJpdmF0ZQ" not in json.dumps(provider.task) and "answer" not in json.dumps(provider.task)


def test_route_requirements_match_child_construction_for_an_orchestrator(monkeypatch):
    """Requirements come from the same helper _build_child_agent uses: an orchestrator child keeps delegation."""
    from agent.subagents import spawn

    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: True)
    monkeypatch.setattr(spawn, "_get_max_spawn_depth", lambda: 3)
    parent = SimpleNamespace(enabled_toolsets=["file", "terminal"], disabled_toolsets=[], _delegate_depth=0)
    provider = RecordingProvider()
    _capture(monkeypatch, provider)

    spawn.delegate_task(tasks=[{"goal": "Refactor the parser module and add tests for it"}], parent_agent=parent)

    role, enabled, disabled = spawn._child_capabilities(parent, None)
    assert role == "orchestrator"
    assert provider.task["requirements"] == {
        "toolsets": [name for name in enabled if name not in disabled], "has_images": False,
        "structured_output": False, "role": "orchestrator",
    }
    assert "delegation" in provider.task["requirements"]["toolsets"]


def test_route_requirements_follow_depth_limit_to_leaf(monkeypatch):
    from agent.subagents import spawn

    monkeypatch.setattr(spawn, "_get_orchestrator_enabled", lambda: True)
    monkeypatch.setattr(spawn, "_get_max_spawn_depth", lambda: 2)
    parent = SimpleNamespace(enabled_toolsets=["file"], disabled_toolsets=[], _delegate_depth=1)
    provider = RecordingProvider()
    _capture(monkeypatch, provider)

    spawn.delegate_task(goal="Summarize", parent_agent=parent)

    assert provider.task["requirements"]["role"] == "leaf"
    assert "delegation" not in provider.task["requirements"]["toolsets"]


def test_credentials_cfg_callers_keep_their_unrouted_tasks(monkeypatch):
    """/review-style internal callers own their route: their tasks reach _routes_for unchanged."""
    from agent.subagents import spawn

    parent = SimpleNamespace(enabled_toolsets=["file"], disabled_toolsets=[])
    provider = RecordingProvider()
    seen = _capture(monkeypatch, provider)

    spawn.delegate_task(goal="Review the diff", parent_agent=parent, credentials_cfg={"model": "m"})

    assert seen["credentials_cfg"] == {"model": "m"}
    assert seen["tasks"] == [{"goal": "Review the diff", "context": None, "role": "leaf"}]
    assert provider.task is None
