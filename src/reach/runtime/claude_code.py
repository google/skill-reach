# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Drive Claude Code as an agent evaluation runtime."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from math import floor
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, override

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    computed_field,
    model_serializer,
)
from pydantic import ValidationError as PydanticValidationError

from reach.catalog import resident_skills
from reach.config import DEFAULT_CLAUDE_MODEL, agent_default_model
from reach.runtime import (
    CatalogFit,
    CliAgentRuntime,
    CliOptions,
    SessionStatus,
    SessionSummary,
    SkillRoot,
    VertexOptions,
)
from reach.runtime._env import sync_claude_settings_env
from reach.runtime._fs import ensure_private_directory
from reach.runtime._subprocess import (
    iter_json_lines,
    process_failure_reason,
)
from reach.runtime.claude_listing import (
    BUDGET_FRACTION_PLACES,
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_COMPLETION_WINDOW,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_LISTING_BUDGET_CHARS,
    WIDE,
    ZERO_WIDTH,
    ListingEntry,
    SkillListing,
    _listing_profile,
    budget_fraction_for,
    display_width,
    fit_skill_listing,
    listing_budget_chars,
    listing_chars,
    parse_fraction,
)
from reach.runtime.generator import BaseTextGenerator

if TYPE_CHECKING:
    from pydantic_core.core_schema import SerializerFunctionWrapHandler

    from reach.models import Catalog, Skill

__all__ = [
    "BUDGET_FRACTION_PLACES",
    "DEFAULT_CHARS_PER_TOKEN",
    "DEFAULT_COMPLETION_WINDOW",
    "DEFAULT_CONTEXT_WINDOW",
    "DEFAULT_DENIED_TOOLS",
    "DEFAULT_ENABLED_PLUGINS",
    "DEFAULT_ISOLATION_ENV_VARS",
    "DEFAULT_LISTING_BUDGET_CHARS",
    "DEFAULT_SKILL_OVERRIDES",
    "EXPECTED_TERMINAL_SUBTYPES",
    "POSIX_ENTERPRISE_SKILL_DIRS",
    "REQUIRED_TOOLS",
    "SKILL_TOOL_NAME",
    "WIDE",
    "ZERO_WIDTH",
    "ClaudeCodeOptions",
    "ClaudeCodeRuntime",
    "ClaudeGenerator",
    "ListingEntry",
    "SkillListing",
    "StreamSummary",
    "budget_fraction_for",
    "display_width",
    "enterprise_skill_dirs",
    "fit_skill_listing",
    "inherited_skill_dirs",
    "listing_budget_chars",
    "listing_chars",
    "parse_fraction",
    "parse_stream",
    "user_skills_dir",
]

#: Tool-use block name that indicates a skill selection.
SKILL_TOOL_NAME = "Skill"

#: Subtype emitted when the turn cap terminates an evaluation probe.
EXPECTED_TERMINAL_SUBTYPES = frozenset({"success", "error_max_turns", "early_exit"})

#: Allowed tool identifier for skill selection.
REQUIRED_TOOLS = frozenset({SKILL_TOOL_NAME})

#: Tools explicitly denied to restrict model execution to skill selection.
DEFAULT_DENIED_TOOLS: tuple[str, ...] = (
    "Artifact",
    "Bash",
    "BashOutput",
    "CronCreate",
    "CronDelete",
    "CronList",
    "Edit",
    "EnterPlanMode",
    "EnterWorktree",
    "ExitPlanMode",
    "ExitWorktree",
    "Glob",
    "Grep",
    "KillShell",
    "MultiEdit",
    "NotebookEdit",
    "Read",
    "ReportFindings",
    "ScheduleWakeup",
    "SendMessage",
    "Task",
    "TaskCreate",
    "TaskGet",
    "TaskList",
    "TaskOutput",
    "TaskStop",
    "TaskUpdate",
    "TodoWrite",
    "ToolSearch",
    "WebFetch",
    "WebSearch",
    "Workflow",
    "Write",
)

#: Bundled skills explicitly disabled via skillOverrides settings.
DEFAULT_SKILL_OVERRIDES: Mapping[str, str] = {
    "doctor": "off",
    "plugin-authoring": "off",
}

#: Built-in Claude Code mods (@builtin) explicitly disabled via enabledPlugins settings.
DEFAULT_ENABLED_PLUGINS: Mapping[str, bool] = {
    "cc-plugin-agents-md@builtin": False,
    "cc-plugin-diff@builtin": False,
    "cc-plugin-plugin-authoring@builtin": False,
    "cc-plugin-telemetry@builtin": False,
    "cc-plugin-you-should-know@builtin": False,
}


class ClaudeCodeOptions(VertexOptions, CliOptions):
    """Specify runtime configuration options for the Claude Code CLI agent."""

    executable: str = "claude"
    model: str = Field(
        default_factory=lambda: agent_default_model("claude-code") or DEFAULT_CLAUDE_MODEL,
    )
    setting_sources: str = "project"
    denied_tools: tuple[str, ...] = DEFAULT_DENIED_TOOLS
    exclude_dynamic_prompt: bool = True
    disable_bundled_skills: bool = True
    skill_overrides: Mapping[str, str] = Field(
        default_factory=lambda: dict(DEFAULT_SKILL_OVERRIDES),
    )
    enabled_plugins: Mapping[str, bool] = Field(
        default_factory=lambda: dict(DEFAULT_ENABLED_PLUGINS),
    )
    skill_listing_budget_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    skill_listing_max_desc_chars: int | None = Field(default=None, gt=0)
    tools: str | None = "Skill"
    strict_mcp_config: bool = True
    no_session_persistence: bool = True
    config_dir: Path | None = None
    isolation_dir_field: ClassVar[str | None] = "config_dir"

    @model_serializer(mode="wrap")
    def _omit_unset_listing_controls(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, Any]:
        """Exclude unset listing budget fields from serialized dictionary."""
        payload: dict[str, Any] = handler(self)
        for key in ("skill_listing_budget_fraction", "skill_listing_max_desc_chars"):
            if payload.get(key) is None:
                payload.pop(key, None)
        return payload

    def settings_json(self) -> str | None:
        """Render inline JSON configuration string for the --settings argument."""
        payload: dict[str, object] = {}
        if self.disable_bundled_skills:
            payload["disableBundledSkills"] = True
            if self.skill_overrides:
                payload["skillOverrides"] = dict(self.skill_overrides)
            if self.enabled_plugins:
                payload["enabledPlugins"] = dict(self.enabled_plugins)
        else:
            if self.skill_overrides and self.skill_overrides != DEFAULT_SKILL_OVERRIDES:
                payload["skillOverrides"] = dict(self.skill_overrides)
            if self.enabled_plugins and self.enabled_plugins != DEFAULT_ENABLED_PLUGINS:
                payload["enabledPlugins"] = dict(self.enabled_plugins)
        if self.skill_listing_budget_fraction is not None:
            payload["skillListingBudgetFraction"] = self.skill_listing_budget_fraction
        if self.skill_listing_max_desc_chars is not None:
            payload["skillListingMaxDescChars"] = self.skill_listing_max_desc_chars
        return json.dumps(payload, sort_keys=True) if payload else None


class StreamSummary(SessionSummary):
    """Aggregate invocations, telemetry, and observed catalog from stream logs."""

    result_subtype: str | None = None
    retries: int = 0

    @property
    def leaked_tools(self) -> tuple[str, ...]:
        """Return tuple of tools executed that were not in the required tool set."""
        return tuple(sorted(set(self.observed_tools) - REQUIRED_TOOLS))


POSIX_ENTERPRISE_SKILL_DIRS: tuple[Path, ...] = (
    Path("/Library/Application Support/ClaudeCode/skills"),
    Path("/etc/claude-code/skills"),
)


def enterprise_skill_dirs() -> tuple[Path, ...]:
    """Return configured enterprise managed skill directories."""
    managed = os.environ.get("PROGRAMDATA")
    if not managed:
        return POSIX_ENTERPRISE_SKILL_DIRS
    return (*POSIX_ENTERPRISE_SKILL_DIRS, Path(managed) / "ClaudeCode" / "skills")


def user_skills_dir() -> Path:
    """Return user-scoped personal skills directory path under HOME."""
    return Path.home() / ".claude" / "skills"


def inherited_skill_dirs(workdir: Path) -> tuple[Path, ...]:
    """Return ancestor dirs with .claude/skills that could leak into workdir."""
    user_scope = user_skills_dir()
    return tuple(
        found
        for parent in Path(workdir).parents
        if (found := parent / ".claude" / "skills").is_dir() and found != user_scope
    )


def _parse_assistant_event(
    event: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract skill invocations and reasoning/thinking blocks from an assistant event."""
    msg = event.get("message")
    if not isinstance(msg, dict):
        return (), ()
    content = msg.get("content")
    if not isinstance(content, list):
        return (), ()
    invocations: list[str] = []
    thoughts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "thinking" and (thought := block.get("thinking")):
            thoughts.append(str(thought).strip())
        elif block_type == "text" and (text := block.get("text")):
            thoughts.append(str(text).strip())
        elif block_type == "tool_use" and block.get("name") == SKILL_TOOL_NAME:
            tool_input = block.get("input")
            if isinstance(tool_input, dict) and (skill := tool_input.get("skill")):
                invocations.append(str(skill))
    return tuple(invocations), tuple(thoughts)


def _parse_init_event(
    event: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], str]:
    """Extract observed skills, tools, and model name from system init event."""
    skills = event.get("skills")
    observed = tuple(str(s) for s in skills) if isinstance(skills, list) else ()
    available = event.get("tools")
    tools = tuple(str(t) for t in available) if isinstance(available, list) else ()
    named = event.get("model")
    resolved_model = named if isinstance(named, str) and named else ""
    return observed, tools, resolved_model


class ClaudeUsage(BaseModel):
    """Represent usage metrics from Claude Code stream events."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    input_tokens: NonNegativeInt = 0
    cache_creation_input_tokens: NonNegativeInt = 0
    cache_read_input_tokens: NonNegativeInt = 0
    prompt_tokens: NonNegativeInt | None = None
    output_tokens: NonNegativeInt = 0

    @computed_field
    @property
    def total_prompt_tokens(self) -> int | None:
        """Calculate total input/prompt tokens avoiding double-counting."""
        anthropic_input = (
            self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens
        )
        if anthropic_input > 0:
            return anthropic_input
        return self.prompt_tokens


def _extract_usage_prompt_tokens(usage_obj: object) -> int | None:
    """Extract total input/prompt tokens via typed ClaudeUsage model."""
    if not isinstance(usage_obj, dict):
        return None
    try:
        usage = ClaudeUsage.model_validate(usage_obj)
        return usage.total_prompt_tokens
    except PydanticValidationError:
        return None


def _parse_result_event(
    event: dict[str, Any],
) -> tuple[str, float | None, int | None, str | None]:
    """Extract subtype, cost, duration, and any API error message from result event."""
    subtype = str(event.get("subtype") or "unknown")
    # API failures (bad model, auth, context overflow) arrive as subtype "success"
    # with is_error set and the message in "result".
    error = str(event.get("result") or subtype) if event.get("is_error") else None
    raw_cost = event.get("total_cost_usd")
    cost: float | None = None
    if raw_cost is not None:
        try:
            cost = float(raw_cost)
        except (ValueError, TypeError):
            cost = None
    raw_duration = event.get("duration_ms")
    duration: int | None = None
    if raw_duration is not None:
        try:
            duration = int(raw_duration)
        except (ValueError, TypeError):
            duration = None
    return subtype, cost, duration, error


def parse_stream(lines: Iterable[str], early_exit: bool = False) -> StreamSummary:
    """Extract observed catalog, invoked skills, reasoning, and telemetry from events."""
    observed: tuple[str, ...] = ()
    tools: tuple[str, ...] = ()
    invocations: tuple[str, ...] = ()
    reasoning: tuple[str, ...] = ()
    resolved_model = ""
    cost: float | None = None
    duration: int | None = None
    prompt_tokens: int | None = None
    turn_tokens: dict[str, int] = {}
    subtype: str | None = None
    result_error: str | None = None
    retries = 0
    assistant_events = 0
    # Claude Code emits one "assistant" event per content block, all sharing the API
    # message's id, so turns are counted by distinct message id rather than by event.
    turn_ids: set[str] = set()

    for event in iter_json_lines(lines):
        match event.get("type"):
            case "system" if event.get("subtype") == "init":
                observed, tools, model = _parse_init_event(event)
                if model:
                    resolved_model = model
            case "system" if event.get("subtype") == "api_retry":
                retries += 1
            case "assistant":
                assistant_events += 1
                invs, ths = _parse_assistant_event(event)
                invocations += invs
                reasoning += ths
                msg = event.get("message")
                msg_id = (
                    str(msg["id"])
                    if isinstance(msg, dict) and msg.get("id")
                    else f"turn_{assistant_events}"
                )
                turn_ids.add(msg_id)
                usage = msg.get("usage") if isinstance(msg, dict) else event.get("usage")
                if (toks := _extract_usage_prompt_tokens(usage)) is not None:
                    turn_tokens[msg_id] = max(turn_tokens.get(msg_id, 0), toks)
            case "result":
                subtype, cost, duration, result_error = _parse_result_event(event)
                if (toks := _extract_usage_prompt_tokens(event.get("usage"))) is not None:
                    prompt_tokens = toks

    # Cumulative input tokens billed across distinct assistant API turns when terminal result
    # usage is absent (e.g. early_exit=True), deduplicated by message.id within each turn.
    if prompt_tokens is None and turn_tokens:
        prompt_tokens = sum(turn_tokens.values())

    status: SessionStatus | str | None = None
    if early_exit:
        subtype = "early_exit"
        status = SessionStatus.SUCCESS
    elif result_error is not None:
        status = SessionStatus.ERROR
    elif subtype:
        status = SessionStatus.SUCCESS if subtype in EXPECTED_TERMINAL_SUBTYPES else subtype

    return StreamSummary(
        observed_catalog=observed,
        observed_tools=tools,
        invoked_skills=invocations,
        early_exit=early_exit,
        turns_taken=max(1, len(turn_ids)),
        reasoning=reasoning,
        resolved_model=resolved_model,
        cost_usd=cost,
        duration_ms=duration,
        prompt_tokens=prompt_tokens,
        result_subtype=subtype,
        status=status,
        error=(
            f"runtime error: {result_error}"
            if result_error is not None and not early_exit
            else None
        ),
        retries=retries,
    )


#: Environment variables disabling Claude Code features during clean-room isolation.
DEFAULT_ISOLATION_ENV_VARS: tuple[str, ...] = (
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY",
    "CLAUDE_CODE_DISABLE_BUNDLED_SKILLS",
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS",
    "CLAUDE_CODE_DISABLE_GIT_INSTRUCTIONS",
    "CLAUDE_CODE_DISABLE_POLICY_SKILLS",
)


def _apply_claude_options_env(
    env: dict[str, str],
    options: ClaudeCodeOptions,
    *,
    blocked_env_vars: Iterable[str] | None = None,
) -> None:
    """Populate Claude Code provider and isolation environment variables from options."""
    if options.vertex is True:
        env["CLAUDE_CODE_USE_VERTEX"] = "1"
    elif options.vertex is False:
        env.pop("CLAUDE_CODE_USE_VERTEX", None)
    sync_claude_settings_env(
        env,
        blocked_env_vars=blocked_env_vars,
        vertex_override=options.vertex,
    )
    if options.location:
        env["CLOUD_ML_REGION"] = str(options.location)
    if options.project:
        env["ANTHROPIC_VERTEX_PROJECT_ID"] = str(options.project)
    if options.api_key:
        env["ANTHROPIC_API_KEY"] = str(options.api_key)
    elif options.vertex is True:
        env.pop("ANTHROPIC_API_KEY", None)
    if options.disable_bundled_skills:
        for var in DEFAULT_ISOLATION_ENV_VARS:
            env[var] = "1"
    else:
        for var in DEFAULT_ISOLATION_ENV_VARS:
            env.pop(var, None)


class ClaudeCodeRuntime(CliAgentRuntime[ClaudeCodeOptions]):
    """Execute agent skill selection probes via the Claude Code CLI."""

    name = "claude-code"
    options: ClaudeCodeOptions
    api_key_env_var: str | None = "ANTHROPIC_API_KEY"
    _skills_subpath = ".claude/skills"
    isolation_dir_name: ClassVar[str | None] = ".reach_claude_config"

    @override
    def skill_roots(self, workdir: Path) -> tuple[SkillRoot, ...]:
        """Return ordered tuple of skill discovery locations in precedence order."""
        here = Path(workdir).expanduser().resolve()
        candidates: list[tuple[Path, str]] = [
            *((path, "enterprise") for path in enterprise_skill_dirs()),
            (user_skills_dir(), "user"),
            (self.skills_dir(here), "project"),
            *((path, "project") for path in inherited_skill_dirs(here)),
        ]
        found: dict[Path, str] = {}
        for path, scope in candidates:
            resolved = path.expanduser()
            resolved = resolved.resolve() if resolved.is_dir() else resolved
            if resolved.is_dir():
                found.setdefault(resolved, scope)
        return tuple(
            SkillRoot(path=path, scope=scope, precedence=rank)
            for rank, (path, scope) in enumerate(found.items())
        )

    @property
    @override
    def rations_catalog(self) -> bool:
        """Return True indicating Claude Code enforces skill listing character budgets."""
        return True

    @override
    def fit(self, catalog: Catalog, skills: Iterable[Skill]) -> CatalogFit:
        """Evaluate catalog fit against CLI listing budget limits."""
        resident = resident_skills(catalog, list(skills))
        listing = fit_skill_listing(
            resident,
            budget_chars=listing_budget_chars(
                self.options.skill_listing_budget_fraction,
                model=self.options.model,
            ),
            max_desc_chars=self.options.skill_listing_max_desc_chars,
        )
        return CatalogFit(
            allowed=listing.budget_chars,
            asked=listing.full_chars,
            unit="display columns",
            truncated=len(listing.name_only),
            remedy=self._remedy(listing, self.options.model),
            elided_skills=listing.name_only,
        )

    @staticmethod
    def _remedy(listing: SkillListing, model: str) -> str:
        """Generate human-readable guidance on adjusting budget fractions."""
        if not listing.over_budget:
            return ""
        fraction = budget_fraction_for(listing.full_chars, model)
        if fraction is None:
            profile = _listing_profile(model)
            window = floor(profile.context_window * profile.chars_per_token)

            return (
                f"listing exceeds the maximum window of {window:,} columns; "
                "hold fewer skills resident, or shorten their descriptions"
            )
        return (
            f"set skill_listing_budget_fraction = {fraction} under "
            f"[runtime.options], which allows "
            f"{listing_budget_chars(fraction, model):,}"
        )

    @override
    def _validate_install(self, workdir: Path) -> None:
        """Verify workspace does not inherit skills from ancestor directories."""
        inherited = inherited_skill_dirs(workdir)
        if inherited:
            msg = (
                f"workspace {workdir} inherits skills from "
                f"{', '.join(str(p) for p in inherited)}; evaluations require an "
                "isolated catalog. Choose a workspace directory with no parent .claude/skills."
            )
            raise ValueError(msg)

    def build_command(self, query_text: str) -> list[str]:
        """Assemble command-line arguments for running a single-turn probe."""
        options = self.options
        # `-p` is a boolean flag and the prompt is positional, so a query starting with
        # '-' would be parsed as a CLI option. A leading space keeps it a prompt.
        safe_query = f" {query_text}" if query_text.startswith("-") else query_text
        command = [
            options.executable,
            "-p",
            safe_query,
            "--model",
            options.model,
            "--output-format",
            "stream-json",
            "--verbose",
            "--max-turns",
            str(options.max_turns),
            "--setting-sources",
            options.setting_sources,
        ]
        if options.tools:
            command += ["--tools", options.tools]
        if options.strict_mcp_config:
            command.append("--strict-mcp-config")
        if options.denied_tools:
            command += ["--disallowedTools", *options.denied_tools]
        if options.exclude_dynamic_prompt:
            command.append("--exclude-dynamic-system-prompt-sections")
        if options.no_session_persistence:
            command.append("--no-session-persistence")
        inline = options.settings_json()
        if inline is not None:
            command += ["--settings", inline]
        if effort := self.effective_effort:
            command += ["--effort", effort]
        return [*command, *options.extra_args]

    def _extra_residents(self, observed: tuple[str, ...]) -> tuple[str, ...]:
        """Identify undeclared resident skills present in the observed catalog."""
        if not observed or not self._resident:
            return ()
        if not self.options.disable_bundled_skills:
            return ()
        return tuple(sorted(set(observed) - set(self._resident)))

    @override
    def parse_stream(
        self,
        lines: Iterable[str],
        resident: Sequence[str] = (),
        early_exit: bool = False,
    ) -> SessionSummary:
        """Parse CLI stdout lines into a standardized session summary."""
        del resident
        return parse_stream(lines, early_exit=early_exit)

    @override
    def extract_skills_from_line(self, line: str) -> Sequence[str]:
        """Extract invoked skill names from assistant tool calls in event line."""
        try:
            event = json.loads(line.strip())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return ()
        if isinstance(event, dict) and event.get("type") == "assistant":
            invs, _ = _parse_assistant_event(event)
            return invs
        return ()

    @override
    def build_env(self, workdir: Path | None = None) -> dict[str, str]:
        """Assemble process environment with API keys and workspace directory."""
        env = super().build_env(workdir)
        _apply_claude_options_env(env, self.options, blocked_env_vars=self.blocked_env_vars)
        if (iso_dir := self.effective_isolation_dir(workdir)) is not None:
            config_dir = ensure_private_directory(iso_dir)
            env["CLAUDE_CONFIG_DIR"] = str(config_dir)
        return env

    @override
    def validate_outcome(
        self,
        summary: SessionSummary,
        workdir: Path,
    ) -> str | None:
        """Validate terminal subtype, tool leakage, and candidate catalog residency."""
        if err := super().validate_outcome(summary, workdir):
            return err
        subtype = getattr(summary, "result_subtype", "success")
        if subtype not in EXPECTED_TERMINAL_SUBTYPES:
            return f"runtime error: {subtype}"
        observed_catalog = getattr(summary, "observed_catalog", ())
        if extra := self._extra_residents(observed_catalog):
            return f"residency leak: {', '.join(extra)}"
        return None


class _ClaudeCompletion(BaseModel):
    """Internal model for Claude Code CLI JSON completion envelope."""

    model_config = ConfigDict(frozen=True)

    result: str
    total_cost_usd: float | None = None


_CLAUDE_GEN_TEMP_PREFIX = "reach-claude-gen-"


class ClaudeGenerator(BaseTextGenerator[ClaudeCodeOptions]):
    """Generate text completions using the Claude Code CLI."""

    name: str = "claude-code"
    options: ClaudeCodeOptions
    _temp_dir_prefix: ClassVar[str | None] = _CLAUDE_GEN_TEMP_PREFIX

    def __init__(
        self,
        model: str = "",
        *,
        timeout_s: int = 300,
        options: ClaudeCodeOptions | None = None,
    ) -> None:
        """Initialize Claude generator with model, timeout, and options."""
        if isinstance(options, ClaudeCodeOptions):
            opts = options
        elif model:
            opts = ClaudeCodeOptions(model=model)
        else:
            opts = ClaudeCodeOptions()
        super().__init__(model=opts.model or model, timeout_s=timeout_s, options=opts)

    def build_completion_command(self, prompt: str = "") -> list[str]:
        """Assemble command-line arguments for text completion."""
        del prompt
        command = [
            self.options.executable,
            "-p",
            "--model",
            self.options.model or self.model,
            "--output-format",
            "json",
            "--tools",
            "",
        ]
        if self.options.no_session_persistence:
            command.append("--no-session-persistence")
        if self.options.strict_mcp_config:
            command.append("--strict-mcp-config")
        if self.options.exclude_dynamic_prompt:
            command.append("--exclude-dynamic-system-prompt-sections")
        if effort := self.effective_effort:
            command += ["--effort", effort]
        return [*command, *self.options.extra_args]

    def _failure_reason(self, completed: subprocess.CompletedProcess[str]) -> str:
        """Extract detailed failure reason from completion response."""
        reason = ""
        try:
            reason = _ClaudeCompletion.model_validate_json(completed.stdout).result.strip()
        except PydanticValidationError:
            reason = ""
        if not reason:
            reason = process_failure_reason(completed)
        if "too long" in reason.lower():
            reason += (
                "; the masked prompt carries every resident body, so cap what "
                "the generator is shown with --top-rivals rather than shrinking "
                "the catalog, which would change what the queries are scored "
                "against"
            )
        return reason

    @override
    def build_env(self, isolation_dir: Path | None = None) -> dict[str, str]:
        """Assemble process environment with API keys for Claude Code completion."""
        env = super().build_env(isolation_dir)
        _apply_claude_options_env(env, self.options, blocked_env_vars=self.blocked_env_vars)
        if (iso_dir := self.effective_isolation_dir(isolation_dir)) is not None:
            env["CLAUDE_CONFIG_DIR"] = str(ensure_private_directory(iso_dir))
        return env

    @override
    def complete(self, prompt: str, *, schema: str | Mapping[str, Any] | None = None) -> str:
        """Execute text completion subprocess and return response string."""
        effective_prompt = self.format_prompt_with_schema(prompt, schema)
        completed = self._run_completion_subprocess(effective_prompt)
        if completed.returncode != 0:
            reason = self._failure_reason(completed)
            msg = f"generation failed: {reason}"
            raise RuntimeError(msg)
        try:
            envelope = _ClaudeCompletion.model_validate_json(completed.stdout)
            self.completion_cost_usd += envelope.total_cost_usd or 0.0
            self.completions += 1
            return envelope.result
        except PydanticValidationError:
            self.completions += 1
            return completed.stdout.strip()
