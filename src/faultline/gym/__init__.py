"""Faultline-Gym: scenario episodes served over HTTP, for models that run on another machine.

The sandboxes need Podman and systemd, which a Kaggle notebook cannot run; the model needs a
GPU, which the laptop does not have. The laptop therefore runs the environment server
(:mod:`faultline.gym.server`) behind a tunnel, and the notebook runs the unchanged agent loop
with a :class:`~faultline.gym.client.RemoteExecutor` in place of the sandbox's executor.

The server owns everything that decides a score: which instances may run, the sandbox, the
recheck of every command against the allowlist, grading, fix verification and the result files.
The client only chooses the model's moves.
"""
