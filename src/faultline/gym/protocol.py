"""Request and response bodies of the environment server's HTTP API, shared with the client.

    POST /plan                    a config's unfinished trials
    POST /episodes                open an episode (asynchronous: poll GET /episodes/<id>)
    GET  /episodes/<id>           its state
    POST /episodes/<id>/run       run one argv in the sandbox as the agent user
    POST /episodes/<id>/realpath  resolve a path in the sandbox
    POST /episodes/<id>/read      read a file in the sandbox (path policy rechecked)
    POST /episodes/<id>/finish    grade the run and write its result (asynchronous)
    DELETE /episodes/<id>         abandon an episode without a result
    GET  /health                  server commit and load

Opening and finishing can take longer than a tunnel lets a request wait (sandbox start-up,
injection, fix verification), so both return at once and the client polls the episode's state.
Every request carries ``Authorization: Bearer <token>``.
"""

from typing import Any, Literal

from pydantic import BaseModel, Field

from faultline.bench.harness import AgentOutcome, BenchConfig

EpisodeState = Literal["starting", "ready", "grading", "done", "failed"]
EPISODE_ID = r"^[a-f0-9]{32}$"


class PlanRequest(BaseModel):
    config: BenchConfig
    git_commit: str


class TrialRef(BaseModel):
    template_id: str
    seed: int
    trial: int


class PlanResponse(BaseModel):
    trials: list[TrialRef]  # unfinished, in a stable order
    done: int
    successes: dict[str, int] = {}  # verified fixes per template so far


class OpenRequest(BaseModel):
    episode_id: str = Field(pattern=EPISODE_ID)  # chosen by the client, so retries are safe
    config: BenchConfig
    trial: TrialRef


class EpisodeStatus(BaseModel):
    episode_id: str
    state: EpisodeState
    run_id: str | None = None
    user_report: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None  # the TrialResult, once done


class RunRequest(BaseModel):
    argv: list[str] = Field(min_length=1)
    timeout: float = Field(gt=0)


class RunResponse(BaseModel):
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


class PathRequest(BaseModel):
    path: str = Field(min_length=1)
    max_bytes: int = Field(default=0, ge=0)


class RealpathResponse(BaseModel):
    path: str


class ReadResponse(BaseModel):
    data_b64: str | None = None
    # "not_found" or "os_error"; the client raises the matching exception for the tool.
    error: Literal["not_found", "os_error"] | None = None
    message: str = ""


class FinishRequest(BaseModel):
    outcome: AgentOutcome
    events: list[dict[str, Any]]  # the agent's trace events, from run_start to run_end


class Health(BaseModel):
    git_commit: str
    episodes: int
    max_episodes: int
    allow_test: bool
