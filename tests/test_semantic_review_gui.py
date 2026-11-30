from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest

from voice_subtitle_translator.domain import ASRCandidate, ModelDescriptor, ProjectSettings, Segment
from voice_subtitle_translator.gui import semantic_review_dialog as gui
from voice_subtitle_translator.project import Project
from voice_subtitle_translator.providers.openai_compatible import ProviderConfig
from voice_subtitle_translator.review_changes import apply_review_choice
from voice_subtitle_translator.semantic_review import ReviewCandidate, ReviewComparison, ReviewIssue
from voice_subtitle_translator.subtitles import ExportContent, parse_srt, render_srt


def _rows() -> list[Segment]:
    return [
        Segment(700, 1980, "魔女なの？", order_key=0,
                translated_text="你是魔女吗？", translation_source_revision=1),
        Segment(2525, 3810, "そうだね", order_key=1,
                translated_text="是啊", translation_source_revision=1),
    ]


def _output_fixture(tmp_path):
    project = Project.create_state(tmp_path / "test.sqlite3", ProjectSettings())
    rows = _rows()
    project.replace_all_segments(rows, reason="recognition")
    source, chinese = tmp_path / "source" / "scene.srt", tmp_path / "chinese" / "scene.srt"
    source.parent.mkdir()
    chinese.parent.mkdir()
    source.write_text(render_srt(rows, ExportContent.SOURCE), encoding="utf-8-sig")
    chinese.write_text(render_srt(rows, ExportContent.TRANSLATION), encoding="utf-8-sig")
    project.set_meta("source_srt", str(source))
    return project, source, chinese


def test_confirmed_source_edit_keeps_original_and_other_cues(tmp_path):
    project, source, chinese = _output_fixture(tmp_path)
    with project:
        rows = project.list_segments()
        raw = source.read_bytes()
        apply_review_choice(
            project, rows[0], source_text="ドMなの？", translated_text="你是抖 M 吗？",
            original_srt=source, chinese_srt=chinese, corrected_root=tmp_path / "corrected",
        )
        assert source.read_bytes() == raw
        assert project.get_meta("source_srt") == str(source)
        corrected = parse_srt(project.get_meta("review_source_srt"))
        assert [(r.start_ms, r.end_ms) for r in corrected] == [(700, 1980), (2525, 3810)]
        assert [r.source_text for r in corrected] == ["ドMなの？", "そうだね"]
        assert [r.source_text for r in parse_srt(chinese)] == ["你是抖 M 吗？", "是啊"]
        result = project.list_segments()
        assert result[1] == rows[1]
        assert result[0].id == rows[0].id
        assert result[0].human_locked and result[0].has_valid_translation
        assert result[0].source_revision == rows[0].source_revision + 1
    with Project.open(project.path) as reopened:
        assert reopened.list_segments()[0].source_text == "ドMなの？"


def test_translation_only_does_not_increase_source_revision(tmp_path):
    project, source, chinese = _output_fixture(tmp_path)
    with project:
        original = project.list_segments()[0]
        apply_review_choice(
            project, original, source_text=original.source_text, translated_text="你是个女巫吗？",
            original_srt=source, chinese_srt=chinese, corrected_root=tmp_path / "corrected",
        )
        assert not project.get_meta("review_source_srt")
        assert project.get_segment(original.id) == replace(
            original, translated_text="你是个女巫吗？"
        )


@pytest.mark.parametrize("failure", ["stale", "disk", "invalid"])
def test_review_does_not_overwrite_concurrent_or_invalid_edits(tmp_path, failure):
    project, source, chinese = _output_fixture(tmp_path)
    with project:
        original = project.list_segments()[0]
        translation = "这里选一个"
        if failure == "stale":
            project.save_translation(original.id, "其他译文")
        elif failure == "disk":
            chinese.write_text(chinese.read_text(encoding="utf-8-sig").replace("是啊", "对"),
                               encoding="utf-8-sig")
        else:
            translation = "第一条\n\n第二条"
        before = chinese.read_bytes()
        with pytest.raises(ValueError):
            apply_review_choice(
                project, original, source_text="別の候補", translated_text=translation,
                original_srt=source, chinese_srt=chinese, corrected_root=tmp_path / "corrected",
            )
        assert chinese.read_bytes() == before
        assert not project.get_meta("review_source_srt")
        assert project.get_segment(original.id).source_text == original.source_text


def test_gui_scan_and_compare_requires_explicit_adoption(qtbot, tmp_path, monkeypatch):
    rows = _rows()
    reviewer = Mock()
    reviewer.scan.return_value = [ReviewIssue(rows[0].id, "possible_asr", "与对话主题不符")]
    reviewer.compare.return_value = ReviewComparison(
        rows[0].id, (ReviewCandidate(rows[0].source_text, "你是魔女吗？", True),
                     ReviewCandidate("ドMなの？", "你是抖 M 吗？", False)),
        1, "第二候选与前文更搭",
    )
    monkeypatch.setattr(gui, "SemanticReviewer", Mock(return_value=reviewer))
    monkeypatch.setattr(gui, "OpenAICompatibleProvider", Mock())
    audio = Mock()
    audio.run.return_value = ASRCandidate(700, 1980, "ドMなの？", "ja")
    apply_choice = Mock(return_value=rows)
    dialog = gui.SemanticReviewDialog(
        segments=rows, media=tmp_path / "source.wav", config=ProviderConfig(),
        model="review-model", target_language="zh-Hans", glossary=[], local_server=None,
        local_model_path="", audio_service=audio, device="cpu", compute_type="int8",
        alternate_models=[ModelDescriptor(
            id="alternate", display_name="测试模型", source="", version="", license="",
            sha256="", size_bytes=0, languages=("ja",), recommended_vram_mb=0,
            runtime="ctranslate2",
        )], apply_choice=apply_choice,
    )
    qtbot.addWidget(dialog)
    dialog.scan_button.click()
    qtbot.waitUntil(lambda: dialog.thread is None)
    assert "疑似听错" in dialog.issues_list.item(0).text()
    assert "与对话主题不符" in dialog.detail.toPlainText()
    dialog.audio_button.click()
    qtbot.waitUntil(lambda: dialog.thread is None)
    assert audio.run.call_args.args[1:] == (700, 1980)
    assert reviewer.compare.call_args.kwargs["candidate_texts"] == ["ドMなの？"]
    assert not dialog.apply_button.isEnabled()
    apply_choice.assert_not_called()
    dialog.candidates.setCurrentIndex(1)
    assert dialog.apply_button.isEnabled()
    dialog.apply_button.click()
    assert apply_choice.call_args.args[0] is rows[0]
    assert apply_choice.call_args.args[1].source_text == "ドMなの？"
