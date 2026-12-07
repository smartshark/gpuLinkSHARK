"""Core optimal-path issue/PR linking logic using Cloudflare Clef."""

from __future__ import annotations

import json
import logging
import re
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mongoengine import connect
from pycoshark.mongomodels import (
    Commit,
    Issue,
    IssueSystem,
    Project,
    PullRequest,
    PullRequestSystem,
    VCSSystem,
)
from pycoshark.utils import create_mongodb_uri_string

from gpulinkshark.clef_client import SystemOneClient
from gpulinkshark.config import Config

MAX_CLEF_QUESTIONS = 64

_MD_STRIP_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|<!--[\s\S]*?-->", re.MULTILINE)
_GH_SLUG_RE = re.compile(r"github\.com/(?:repos/)?(?P<slug>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE)
_SHA_TOKEN_RE = re.compile(r"\b[0-9a-f]{40}\b", re.IGNORECASE)
# Expected matches (group 'num'):
#   "#123", "(#123)", "GH-123", "gh-123", "fixes 123", "PR 123", "issue_123",
#   "org/repo#123", "https://github.com/org/repo/issues/123" -> "123"
# Non-matches:
#   "v123", "foo123" (preceded by [A-Za-z0-9]), "123abc" (no trailing word boundary)
_CANDIDATE_NUM_RE = re.compile(r"(?<![A-Za-z0-9])(?:#|GH-)?(?P<num>[0-9]+)\b", re.IGNORECASE)


class OptimalPathError(RuntimeError):
    """Raised whenever database state or input diverges from the optimal path."""


@dataclass(frozen=True, slots=True)
class CandidateMeta:
    """Metadata for an existing Issue/PR number in the target repository."""

    external_id: str
    issue: Issue
    title: str
    is_pull_request: bool
    status: str | None
    created_at_iso: str | None


class GpuLinkSHARK:
    """Links commits to same-repository GitHub Issues/PRs via Clef."""

    def __init__(self, cfg: Config, client: SystemOneClient | None = None) -> None:
        self._cfg = cfg
        self._client = client or SystemOneClient(
            endpoint_url=cfg.clef_url,
            model=cfg.clef_model,
            timeout_s=cfg.request_timeout_s,
        )
        self._log = logging.getLogger("gpulinkshark")

    def run(self) -> int:
        """Execute linking for the configured project and return total links created."""
        if self._cfg.wait_for_clef_s > 0.0:
            self._log.info("Waiting up to %.0fs for Clef at %s", self._cfg.wait_for_clef_s, self._client.health_url())
            self._client.wait_until_ready(timeout_s=self._cfg.wait_for_clef_s)

        uri = create_mongodb_uri_string(
            self._cfg.db_user,
            self._cfg.db_password,
            self._cfg.db_host,
            self._cfg.db_port,
            self._cfg.db_authentication,
            self._cfg.ssl_enabled,
        )
        connect(self._cfg.db_database, host=uri)

        project = self._get_single(Project.objects(name=self._cfg.project_name), f"Project {self._cfg.project_name!r}")
        vcs_system = self._get_single(VCSSystem.objects(project_id=project.id), f"VCSSystem for {self._cfg.project_name!r}")
        gh_issue_systems = [
            (its, self._extract_github_slug(its.url))
            for its in IssueSystem.objects(project_id=project.id)
            if getattr(its, "url", None) and "github" in its.url.lower()
        ]
        if not gh_issue_systems:
            raise OptimalPathError(f"Expected a GitHub IssueSystem for {self._cfg.project_name!r}")
        issue_system, repo_slug = max(
            gh_issue_systems,
            key=lambda p: (getattr(p[0], "collection_date", None) is not None, getattr(p[0], "collection_date", None) or ""),
        )

        candidates_by_id = self._build_candidate_index(project.id, issue_system.id)
        self._log.info("Loaded %d Issue/PR candidates for %s", len(candidates_by_id), repo_slug)

        total_links = 0
        commits_qs = Commit.objects(vcs_system_ids=vcs_system.id).only(
            "id", "revision_hash", "vcs_system_ids", "message", "author_date"
        )
        if self._cfg.limit is not None:
            commits_qs = commits_qs.limit(self._cfg.limit)

        # Materialize lightweight commit tuples so long-running Clef HTTP calls cannot hit MongoDB's cursor timeout.
        commits = list(commits_qs)
        total_commits = len(commits)
        self._log.info("Processing %d commits for %s", total_commits, repo_slug)

        jsonl_path = Path(self._cfg.dry_run_jsonl) if self._cfg.dry_run_jsonl else None
        if jsonl_path is not None:
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        next_progress_pct = 5
        with (jsonl_path.open("w", encoding="utf-8") if jsonl_path is not None else nullcontext()) as jsonl_file:
            for idx, commit in enumerate(commits, start=1):
                linked_ids, decision_record = self.evaluate_commit(commit, repo_slug, candidates_by_id)
                if jsonl_file is not None and decision_record is not None:
                    jsonl_file.write(json.dumps(decision_record) + "\n")
                if linked_ids:
                    if self._cfg.dry_run:
                        self._log.info("[DRY-RUN] %s -> %s", commit.revision_hash, linked_ids)
                    else:
                        Commit.objects(id=commit.id).update_one(set__linked_issue_ids=linked_ids)
                    total_links += len(linked_ids)
                pct = (idx * 100) // total_commits
                if pct >= next_progress_pct:
                    self._log.info(
                        "Progress %s: %d/%d commits (%d%%), %d links created",
                        repo_slug,
                        idx,
                        total_commits,
                        pct,
                        total_links,
                    )
                    next_progress_pct = ((pct // 5) + 1) * 5

        if jsonl_path is not None:
            self._log.info("Wrote dry-run decisions to %s", jsonl_path)
        self._log.info("Finished linking %s: %d total links created", repo_slug, total_links)
        return total_links

    def link_commit(
        self,
        commit: Commit,
        repo_slug: str,
        candidates_by_id: dict[str, CandidateMeta],
    ) -> list[Any]:
        """Evaluate candidate numbers in a single commit message using Clef."""
        linked_ids, _ = self.evaluate_commit(commit, repo_slug, candidates_by_id)
        return linked_ids

    def evaluate_commit(
        self,
        commit: Commit,
        repo_slug: str,
        candidates_by_id: dict[str, CandidateMeta],
    ) -> tuple[list[Any], dict[str, Any] | None]:
        """Evaluate candidate numbers in a commit and return (linked_ids, decision_record)."""
        if not isinstance(commit.message, str):
            raise OptimalPathError(f"Commit {commit.revision_hash} has non-string message: {commit.message!r}")

        candidate_nums = [n for n in self.extract_candidate_numbers(commit.message) if n in candidates_by_id]
        if not candidate_nums:
            return [], None

        author_date = getattr(commit, "author_date", None)
        state = self._format_prose_state(
            repo_slug=repo_slug,
            commit_hash=commit.revision_hash,
            commit_date=author_date.isoformat() if author_date is not None else "unknown",
            commit_message=commit.message,
            candidate_nums=candidate_nums,
            candidates_by_id=candidates_by_id,
        )

        answers: dict[str, float] = {}
        for start in range(0, len(candidate_nums), MAX_CLEF_QUESTIONS):
            chunk = candidate_nums[start : start + MAX_CLEF_QUESTIONS]
            questions = {
                f"ref_{num}": {
                    "type": "noul",
                    "instructions": (
                        f"Does the number {num} in the commit message refer to an Issue or Pull Request "
                        f"of repository {repo_slug}?"
                    ),
                }
                for num in chunk
            }
            answers.update(self._client.decide_nouls(state, questions))

        linked_ids: list[Any] = []
        candidate_decisions: dict[str, Any] = {}
        for num in candidate_nums:
            prob = answers[f"ref_{num}"]
            linked = prob >= self._cfg.threshold
            if linked:
                linked_ids.append(candidates_by_id[num].issue.id)
            meta = candidates_by_id[num]
            candidate_decisions[num] = {
                "title": meta.title,
                "is_pull_request": meta.is_pull_request,
                "probability": round(prob, 6),
                "linked": linked,
            }

        record = {
            "revision_hash": commit.revision_hash,
            "message": commit.message,
            "candidates": candidate_decisions,
            "linked_issue_ids": [str(obj_id) for obj_id in linked_ids],
        }
        return linked_ids, record

    @staticmethod
    def _format_prose_state(
        repo_slug: str,
        commit_hash: str,
        commit_date: str,
        commit_message: str,
        candidate_nums: list[str],
        candidates_by_id: dict[str, CandidateMeta],
    ) -> str:
        candidate_lines = []
        for num in candidate_nums:
            meta = candidates_by_id[num]
            kind = "pull_request" if meta.is_pull_request else "issue"
            candidate_lines.append(
                f"- {num} (type={kind}, status={meta.status or 'unknown'}, "
                f"created_at={meta.created_at_iso or 'unknown'}): {meta.title}"
            )
        candidates_block = "\n".join(candidate_lines)
        return (
            "You are a researcher validating data in a software repository. "
            "Your task is to determine if a number within a commit message is a link to an issue "
            "or pull request of the same repository.\n\n"
            "As input, you are provided with the repository name, the commit date, the commit message, "
            "and for each candidate number its type (issue or pull_request), status, creation date, and title.\n\n"
            f"Repository: {repo_slug}\n"
            f"Commit hash: {commit_hash}\n"
            f"Commit date: {commit_date}\n"
            f"Commit message:\n{commit_message}\n\n"
            f"Candidate issues/PRs:\n{candidates_block}"
        )

    @staticmethod
    def extract_candidate_numbers(message: str) -> list[str]:
        """Extract unique integer tokens from a commit message, preserving order."""
        git_svn_start = message.find("git-svn-id:")
        if git_svn_start >= 0:
            message = message[:git_svn_start]

        cleaned = _MD_STRIP_RE.sub(" ", message)
        cleaned = _SHA_TOKEN_RE.sub(" ", cleaned)

        seen: set[str] = set()
        result: list[str] = []
        for match in _CANDIDATE_NUM_RE.finditer(cleaned):
            num = match.group("num")
            if num not in seen:
                seen.add(num)
                result.append(num)
        return result

    @staticmethod
    def _extract_github_slug(url: str) -> str:
        if not url or "github" not in url.lower():
            raise OptimalPathError(f"Expected a GitHub IssueSystem URL, got: {url!r}")
        match = _GH_SLUG_RE.search(url)
        if not match:
            raise OptimalPathError(f"Could not extract owner/repo slug from URL: {url!r}")
        slug = match.group("slug")
        return slug[:-4].lower() if slug.endswith(".git") else slug.lower()

    @staticmethod
    def _get_single(queryset: Any, label: str) -> Any:
        items = list(queryset)
        if len(items) != 1:
            raise OptimalPathError(f"Expected exactly 1 {label}, found {len(items)}")
        return items[0]

    @staticmethod
    def _build_candidate_index(project_id: Any, issue_system_id: Any) -> dict[str, CandidateMeta]:
        pr_systems = list(PullRequestSystem.objects(project_id=project_id))
        pr_sys_ids = [prs.id for prs in pr_systems]
        prs_by_ext_id: dict[str, PullRequest] = {}
        if pr_sys_ids:
            for pr in PullRequest.objects(pull_request_system_ids__in=pr_sys_ids):
                if not pr.external_id:
                    raise OptimalPathError(f"PullRequest {pr.id} is missing external_id")
                prs_by_ext_id[pr.external_id] = pr

        index: dict[str, CandidateMeta] = {}
        for issue in Issue.objects(issue_system_ids=issue_system_id):
            if not issue.external_id:
                raise OptimalPathError(f"Issue {issue.id} is missing external_id")
            if issue.external_id in index:
                raise OptimalPathError(f"Duplicate Issue external_id {issue.external_id!r}")

            pr = prs_by_ext_id.get(issue.external_id)
            is_pr = bool(getattr(issue, "is_pull_request", False) or pr is not None)
            title = issue.title or (pr.title if pr is not None else "") or ""
            created_at = issue.created_at.isoformat() if getattr(issue, "created_at", None) else None
            index[issue.external_id] = CandidateMeta(
                external_id=issue.external_id,
                issue=issue,
                title=title,
                is_pull_request=is_pr,
                status=getattr(issue, "status", None),
                created_at_iso=created_at,
            )

        missing_pr_issues = set(prs_by_ext_id.keys()) - set(index.keys())
        if missing_pr_issues:
            sample = sorted(missing_pr_issues)[:5]
            raise OptimalPathError(
                f"PullRequest documents lack corresponding Issue documents for external_ids: {sample}"
            )

        return index
