"""Each resolver claims and normalizes its own link scheme; auto-detection."""

from org_rag.formats import ParsedFile, parser_for
from org_rag.resolvers import (
    DenoteResolver,
    OrgRoamResolver,
    PlainResolver,
    RawTarget,
    WikilinkResolver,
    detect_resolvers,
)

from conftest import FIXTURES


def _empty_parsed(front_matter=None, drawer=None):
    return ParsedFile(front_matter or {}, drawer or {}, [])


def _parse_vault_files(vault_name):
    vault = FIXTURES / vault_name
    parsed = {}
    for path in sorted(vault.rglob("*")):
        if path.is_file() and (fmt := parser_for(str(path))):
            parsed[path.relative_to(vault).as_posix()] = fmt.parse(str(path))
    return parsed


def test_org_roam_identifier_and_claims():
    r = OrgRoamResolver()
    parsed = _empty_parsed(drawer={"ID": "uuid-1"})
    assert r.identifier(parsed, "x.org") == "uuid-1"
    assert r.identifier(_empty_parsed(), "x.org") is None

    links = ["[[id:uuid-2][desc]]", "[[denote:123]]", "[[Wiki Link]]", "[[id:uuid-3]]"]
    targets = r.claim_links(links, "x.org")
    assert [t.target for t in targets] == ["uuid-2", "uuid-3"]
    assert r.normalize(targets[0], {}) == "uuid-2"


def test_org_roam_filetags():
    r = OrgRoamResolver()
    parsed = _empty_parsed(front_matter={"filetags": ":health:sleep:"})
    assert r.tags(parsed, "x.org") == ["health", "sleep"]


def test_denote_identifier_from_filename_and_front_matter():
    r = DenoteResolver()
    assert (
        r.identifier(_empty_parsed(), "20260110T080000--sleep__health.org")
        == "20260110T080000"
    )
    parsed = _empty_parsed(front_matter={"identifier": "20260111T090000"})
    assert r.identifier(parsed, "no-pattern.md") == "20260111T090000"
    assert r.identifier(_empty_parsed(), "no-pattern.md") is None


def test_denote_claims_both_syntaxes():
    r = DenoteResolver()
    links = [
        "[[denote:20260111T090000][coffee]]",
        "[desc](denote:20260112T100000)",
        "[[id:uuid]]",
        "[other](https://example.com)",
    ]
    targets = r.claim_links(links, "x.org")
    assert [t.target for t in targets] == ["20260111T090000", "20260112T100000"]


def test_denote_filename_keywords_become_tags():
    r = DenoteResolver()
    tags = r.tags(_empty_parsed(), "20260110T080000--sleep-hygiene__health_sleep.org")
    assert tags == ["health", "sleep"]


def test_wikilink_claims_and_normalizes_via_title_index():
    r = WikilinkResolver()
    links = [
        "[[Coffee and Sleep]]",
        "[[Daily 2026-01-15#Remedy]]",
        "[[Sleep Hygiene|sleep habits]]",
        "[[id:uuid]]",  # scheme → not a wikilink
        "[[target][desc]]",  # org two-bracket form → not a wikilink
    ]
    targets = r.claim_links(links, "x.md")
    assert [t.target for t in targets] == [
        "Coffee and Sleep",
        "Daily 2026-01-15#Remedy",
        "Sleep Hygiene|sleep habits",
    ]
    index = {
        "coffee and sleep": "Coffee and Sleep",
        "daily 2026-01-15": "Daily 2026-01-15",
        "sleep hygiene": "Sleep Hygiene",
    }
    assert [r.normalize(t, index) for t in targets] == [
        "Coffee and Sleep",
        "Daily 2026-01-15",
        "Sleep Hygiene",
    ]
    assert r.normalize(RawTarget("No Such Note", "x.md"), index) is None
    assert r.identifier(_empty_parsed(), "notes/Deep Work.md") == "Deep Work"


def test_wikilink_resolves_aliases_case_insensitively():
    r = WikilinkResolver()
    index = {"sleep habits": "Sleep Hygiene"}
    assert r.normalize(RawTarget("Sleep Habits", "x.md"), index) == "Sleep Hygiene"


def test_plain_resolver_paths():
    r = PlainResolver()
    assert r.identifier(_empty_parsed(), "notes/a.org") == "notes/a.org"
    links = ["[[file:../b.org][b]]", "[c](sub/c.md)", "[ext](https://example.com)"]
    targets = r.claim_links(links, "notes/a.org")
    assert [t.target for t in targets] == ["../b.org", "sub/c.md"]
    index = {"b.org": "b.org", "notes/sub/c.md": "notes/sub/c.md"}
    assert r.normalize(targets[0], index) == "b.org"
    assert r.normalize(targets[1], index) == "notes/sub/c.md"


def test_auto_detection_per_vault():
    roam = [r.name for r in detect_resolvers(_parse_vault_files("roam_vault"))]
    assert roam == ["org-roam", "plain"]

    denote = [r.name for r in detect_resolvers(_parse_vault_files("denote_vault"))]
    assert denote == ["denote", "plain"]

    obsidian = [r.name for r in detect_resolvers(_parse_vault_files("obsidian_vault"))]
    assert obsidian == ["obsidian", "plain"]
