from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from .domain import Segment
from .project import Project
from .subtitles import ExportContent, parse_srt, render_srt


def _cue_text(text: str) -> str:
    lines = text.strip().splitlines()
    if not lines or any(not line.strip() or "\x00" in line or "-->" in line for line in lines):
        raise ValueError("候选字幕含空白段或时间轴，未保存。")
    return "\n".join(lines)


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, prefix=".review-", suffix=".tmp", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_review_choice(
    project: Project,
    expected: Segment,
    *,
    source_text: str,
    translated_text: str,
    original_srt: Path,
    chinese_srt: Path,
    corrected_root: Path,
) -> Path:
    """Explicitly apply one reviewed cue, preserving IDs, timings and the original SRT."""
    if source_text != expected.source_text:
        source_text = _cue_text(source_text)
    translated_text = _cue_text(translated_text)
    original_srt, chinese_srt = original_srt.resolve(), chinese_srt.resolve()
    if original_srt == chinese_srt or not original_srt.is_file():
        raise ValueError("原文字幕缺失或与中文输出重名；未覆盖任何原文字幕。")
    if chinese_srt.exists() and not chinese_srt.is_file():
        raise ValueError("中文字幕输出位置不是文件。")
    previous = chinese_srt.read_bytes() if chinese_srt.exists() else None
    corrected_srt = None
    wrote_chinese = False
    try:
        with project.connection:
            project.connection.execute("BEGIN IMMEDIATE")
            rows = project.list_segments()
            current = next((row for row in rows if row.id == expected.id), None)
            if current is None or any(
                getattr(current, field) != getattr(expected, field)
                for field in (
                    "start_ms",
                    "end_ms",
                    "source_text",
                    "source_revision",
                    "translated_text",
                    "translation_source_revision",
                    "human_locked",
                )
            ):
                raise ValueError("这句字幕已变化，请重新打开复核后再保存。")
            if not all(row.has_valid_translation for row in rows):
                raise ValueError("存在未完成的翻译，请先完成中文 SRT。")
            if previous is not None:
                disk_cues = parse_srt(chinese_srt)
                if [(r.start_ms, r.end_ms, r.source_text) for r in disk_cues] != [
                    (r.start_ms, r.end_ms, (r.translated_text or "").strip()) for r in rows
                ]:
                    raise ValueError("中文 SRT 与当前项目不一致，请先导入磁盘上的译文再复核。")
            source_changed = source_text != current.source_text
            if not source_changed and translated_text == current.translated_text:
                return chinese_srt
            updated = replace(
                current,
                source_text=source_text,
                translated_text=translated_text,
                confidence=None if source_changed else current.confidence,
                source_revision=current.source_revision + int(source_changed),
                translation_source_revision=current.source_revision + int(source_changed),
                human_locked=current.human_locked or source_changed,
            )
            rows = [updated if row.id == updated.id else row for row in rows]
            if source_changed:
                revision_dir = corrected_root.resolve() / f"{project.path.stem}-{uuid4().hex}"
                corrected_srt = revision_dir / original_srt.name
                _write_atomic(
                    corrected_srt, render_srt(rows, ExportContent.SOURCE).encode("utf-8-sig")
                )
                project.connection.execute(
                    """INSERT INTO project_meta(key, value) VALUES ('review_source_srt', ?)
                       ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                    (str(corrected_srt),),
                )
            project.connection.execute(
                """UPDATE segments SET source_text = ?, translated_text = ?, confidence = ?,
                       source_revision = ?, translation_source_revision = ?, human_locked = ?,
                       updated_at = CURRENT_TIMESTAMP WHERE id = ?""",
                (
                    updated.source_text,
                    updated.translated_text,
                    updated.confidence,
                    updated.source_revision,
                    updated.translation_source_revision,
                    int(updated.human_locked),
                    updated.id,
                ),
            )
            if source_changed:
                project._save_revision(updated, "semantic_review")
            if (chinese_srt.read_bytes() if chinese_srt.exists() else None) != previous:
                raise ValueError("中文字幕在保存过程中被其他程序修改，请重新检查。")
            output = render_srt(rows, ExportContent.TRANSLATION).encode("utf-8-sig")
            _write_atomic(chinese_srt, output)
            wrote_chinese = True
    except Exception:
        if wrote_chinese:
            if previous is None:
                chinese_srt.unlink(missing_ok=True)
            else:
                _write_atomic(chinese_srt, previous)
        if corrected_srt is not None:
            corrected_srt.unlink(missing_ok=True)
        raise
    return chinese_srt
