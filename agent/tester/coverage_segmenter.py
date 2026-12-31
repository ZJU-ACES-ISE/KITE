from __future__ import annotations

from pathlib import Path

from skill_library_v2.common import write_json

from .types import CoverageSegment, CoverageSnapshot, TesterCase


def _source_line_map(tester_case: TesterCase) -> dict[int, str]:
    start_line = max(int(tester_case.target_handle.start_line or 0), 1)
    mapping: dict[int, str] = {}
    for offset, line in enumerate(str(tester_case.target_handle.method_source or "").splitlines()):
        mapping[start_line + offset] = line
    return mapping


def build_uncovered_segments(
    tester_case: TesterCase,
    snapshot: CoverageSnapshot,
    *,
    output_dir: str | Path,
    max_window_lines: int = 3,
) -> tuple[list[CoverageSegment], Path]:
    source_map = _source_line_map(tester_case)
    lines = list(snapshot.uncovered_lines or [])
    branches_by_line = {
        int(entry.get("line") or 0): str(entry.get("hint") or "")
        for entry in (snapshot.uncovered_branches or [])
    }

    segments: list[CoverageSegment] = []
    index = 0
    cursor = 0
    while cursor < len(lines):
        start = lines[cursor]
        end = start
        chunk = [start]
        cursor += 1
        while cursor < len(lines):
            current = lines[cursor]
            if current == end + 1 and len(chunk) < max_window_lines:
                chunk.append(current)
                end = current
                cursor += 1
                continue
            break
        snippet_text = "\n".join(str(source_map.get(line_no) or "") for line_no in chunk).strip("\n")
        branch_hints = [
            hint
            for line_no in chunk
            for hint in [branches_by_line.get(line_no, "")]
            if hint
        ]
        segment = CoverageSegment(
            segment_id=f"segment_{index + 1:02d}",
            kind="branch_window" if branch_hints else "line_window",
            start_line=start,
            end_line=end,
            snippet_text=snippet_text,
            coverage_state="uncovered",
            branch_hints=branch_hints,
            focus_reason="Prioritize uncovered branch-bearing regions first." if branch_hints else "Fill uncovered target-method lines.",
            metadata={
                "line_count": len(chunk),
                "absolute_lines": chunk,
            },
        )
        segments.append(segment)
        index += 1

    output_path = Path(output_dir) / "uncovered_segments.json"
    write_json(
        output_path,
        {
            "schema_version": "bugforge.coverup.uncovered_segments.v1",
            "target_handle": tester_case.target_handle.to_dict(),
            "segment_count": len(segments),
            "segments": [segment.to_dict() for segment in segments],
        },
    )
    return segments, output_path
