"""Structural parsing: Org vs Markdown, front matter, code-fence avoidance."""

from org_rag.formats import MarkdownParser, OrgParser, parser_for

from conftest import FIXTURES


def test_org_keywords_and_drawer():
    parsed = OrgParser().parse(str(FIXTURES / "roam_vault" / "sleep-hygiene.org"))
    assert parsed.front_matter["title"] == "Sleep Hygiene"
    assert parsed.front_matter["filetags"] == ":health:sleep:"
    assert parsed.drawer["ID"] == "11111111-1111-1111-1111-111111111111"


def test_org_headings_and_agenda_metadata():
    parsed = OrgParser().parse(str(FIXTURES / "roam_vault" / "daily-2026-01-15.org"))
    todo_nodes = [n for n in parsed.nodes if n.todo_state]
    assert len(todo_nodes) == 1
    node = todo_nodes[0]
    assert node.heading_path == ["Switch to decaf after lunch"]
    assert node.todo_state == "TODO"
    assert node.scheduled == "2026-01-16"


def test_org_raw_links_kept_verbatim():
    parsed = OrgParser().parse(str(FIXTURES / "roam_vault" / "sleep-hygiene.org"))
    preamble = parsed.nodes[0]
    assert (
        "[[id:22222222-2222-2222-2222-222222222222][Coffee and Sleep]]"
        in preamble.raw_links
    )


def test_markdown_front_matter():
    parsed = MarkdownParser().parse(str(FIXTURES / "obsidian_vault" / "Sleep Hygiene.md"))
    assert parsed.front_matter["title"] == "Sleep Hygiene"
    assert parsed.front_matter["tags"] == ["health", "sleep"]
    assert parsed.front_matter["aliases"] == ["sleep habits"]
    assert parsed.drawer == {}


def test_markdown_heading_sections():
    parsed = MarkdownParser().parse(str(FIXTURES / "obsidian_vault" / "Sleep Hygiene.md"))
    paths = [n.heading_path for n in parsed.nodes]
    assert [] in paths  # preamble
    assert ["Evening wind-down checklist"] in paths
    checklist = next(n for n in parsed.nodes if n.heading_path == ["Evening wind-down checklist"])
    assert "cool bedroom" in checklist.raw_text


def test_markdown_wikilinks_and_md_links():
    parsed = MarkdownParser().parse(
        str(FIXTURES / "denote_vault" / "20260111T090000--coffee-sleep__health.md")
    )
    all_links = [link for n in parsed.nodes for link in n.raw_links]
    assert "[the daily journal](denote:20260112T100000)" in all_links

    parsed = MarkdownParser().parse(str(FIXTURES / "obsidian_vault" / "Deep Work.md"))
    all_links = [link for n in parsed.nodes for link in n.raw_links]
    assert "[[Sleep Hygiene|sleep habits]]" in all_links


def test_markdown_code_is_not_structure():
    parsed = MarkdownParser().parse(str(FIXTURES / "obsidian_vault" / "Deep Work.md"))
    headings = [h for n in parsed.nodes for h in n.heading_path]
    assert "this is not a heading" not in headings
    all_links = [link for n in parsed.nodes for link in n.raw_links]
    assert "[[Not A Link]]" not in all_links  # fenced block
    assert "[[Also Not A Link]]" not in all_links  # inline code


def test_parser_for_dispatches_by_extension():
    assert isinstance(parser_for("a/b.org"), OrgParser)
    assert isinstance(parser_for("a/b.md"), MarkdownParser)
    assert isinstance(parser_for("a/b.MARKDOWN"), MarkdownParser)
    assert parser_for("a/b.txt") is None
