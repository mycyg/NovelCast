from __future__ import annotations

from pathlib import Path

from novelcast.ingest import read_source, split_chapters


def test_chinese_and_markdown_chapter_splitting_has_stable_refs() -> None:
    text = """第1章 雨夜

雨落在窗外。李明说：“我们现在出发。”

门被推开了。

# 第二章 清晨

天亮以后，他们抵达车站。
"""
    first = split_chapters(
        text,
        project_id="project-a",
        source_label="book.txt",
        fallback_title="测试小说",
    )
    second = split_chapters(
        text,
        project_id="project-a",
        source_label="book.txt",
        fallback_title="测试小说",
    )
    assert [chapter.title for chapter in first] == ["第1章 雨夜", "第二章 清晨"]
    assert [ref.id for chapter in first for ref in chapter.source_refs] == [
        ref.id for chapter in second for ref in chapter.source_refs
    ]
    assert all(ref.chapter_id == chapter.id for chapter in first for ref in chapter.source_refs)


def test_folder_import_preserves_file_order(tmp_path: Path) -> None:
    folder = tmp_path / "chapters"
    folder.mkdir()
    (folder / "02.md").write_text("# 第二章\n\n后来的事。", "utf-8")
    (folder / "01.txt").write_text("第一章\n\n最初的事。", "utf-8")
    source = read_source(folder)
    assert source.text.index("# 01") < source.text.index("# 02")


def test_utf16_txt_is_detected(tmp_path: Path) -> None:
    path = tmp_path / "novel.txt"
    path.write_bytes("第一章\n你好，世界。".encode("utf-16"))
    assert "你好" in read_source(path).text


def test_indented_prose_export_supports_plain_and_bracketed_chapter_titles() -> None:
    text = """作品名
作者：某作者
简介：
　　一段简介。

📖[第一部分 雪峰]📖

黑夜与雪山
　　第一章正文。
　　仍是正文。

秃子与胖子
　　第二章正文。

［3］旅行新手
　　第三章正文。
"""
    chapters = split_chapters(
        text,
        project_id="project-indented",
        source_label="export.txt",
        fallback_title="作品名",
    )
    assert [chapter.title for chapter in chapters] == ["黑夜与雪山", "秃子与胖子", "旅行新手"]
