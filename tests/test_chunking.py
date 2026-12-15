import pytest

from sfrag.chunking import (_code_only, PathFilter, chunk_file, classify, glob_to_regex, split_apex, split_markdown,
                            window_split)
from sfrag.config import DEFAULT_EXCLUDE, DEFAULT_INCLUDE, Settings

from .conftest import APEX, FIELD


def test_globs():
    assert glob_to_regex("**/*.md").match("README.md")
    assert glob_to_regex("**/*.md").match("docs/a/b.md")
    assert not glob_to_regex("*.md").match("docs/b.md")
    f = PathFilter(DEFAULT_INCLUDE, DEFAULT_EXCLUDE)
    assert f("force-app/main/default/classes/A.cls")
    assert not f("force-app/main/default/classes/A.cls-meta.xml")
    assert not f("force-app/main/default/profiles/Admin.profile-meta.xml")
    assert not f("rag/README.md")


def test_classify():
    m = classify("force-app/main/default/objects/Broker__c/fields/Commission_Rate__c.field-meta.xml")
    assert m["kind"] == "field" and m["sobject"] == "Broker__c" and m["api_name"] == "Commission_Rate__c"
    assert classify("force-app/main/default/objects/Broker__c/Broker__c.object-meta.xml")["sobject"] == "Broker__c"
    assert classify("x/classes/FooTest.cls")["is_test"] is True
    assert classify("x/lwc/commissionBadge/commissionBadge.js")["component"] == "commissionBadge"


def test_split_apex_members():
    header, segs = split_apex(APEX)
    assert header.startswith("public with sharing class CommissionService")
    joined = "\n---\n".join(segs)
    # annotation stays with its method; block comment stays with the method after it
    assert any("@AuraEnabled" in s and "calculate(" in s for s in segs)
    assert any("Looks up the broker" in s and "rateFor(" in s for s in segs)
    assert any("CommissionException" in s for s in segs)
    # braces inside strings/comments don't derail splitting
    assert len(segs) == 4, joined


def test_apex_chunks_carry_class_context():
    chunks = chunk_file("force-app/main/default/classes/CommissionService.cls", APEX, max_chars=500, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert "public with sharing class CommissionService" in c.text
        assert c.metadata["kind"] == "apex_class"


def test_field_xml_flattened():
    [c] = chunk_file("force-app/main/default/objects/Broker__c/fields/Commission_Rate__c.field-meta.xml", FIELD)
    assert "<" not in c.text
    assert "type: Percent" in c.text and "label: Commission Rate" in c.text
    assert "on Broker__c Commission_Rate__c" in c.text


def test_window_split_bounds_and_overlap():
    text = "\n".join(f"line {i} " + "x" * 40 for i in range(200))
    parts = window_split(text, 500, 100)
    assert all(len(p) <= 500 for p in parts)
    assert parts[0].splitlines()[-1] in parts[1].splitlines()[:3]  # overlap carried
    long_line = "y" * 2000
    assert all(len(p) <= 500 for p in window_split(long_line, 500, 100))


def test_window_never_exceeds_max_even_with_overlap():
    # lines just under the limit used to produce chunks of overlap + max_chars
    text = "\n".join(("z" * 30) + "\n" + ("w" * 480) for _ in range(20))
    assert all(len(p) <= 500 for p in window_split(text, 500, 100))


def test_header_ignores_doc_comment_mentioning_class():
    src = "/**\n * This class handles payouts.\n */\npublic with sharing class PayoutService {\n    void a() {}\n}\n"
    header, _ = split_apex(src)
    assert header.startswith("public with sharing class PayoutService")


def test_is_test_detection():
    assert "is_test" not in classify("x/classes/ContestService.cls")
    assert "is_test" not in classify("x/classes/LatestRates.cls")
    assert classify("x/classes/CommissionServiceTest.cls")["is_test"]
    assert classify("x/classes/TestDataFactory.cls")["is_test"]
    src = "@isTest\nprivate class CommissionChecks {\n    @isTest static void t() {}\n}\n"
    assert chunk_file("x/classes/CommissionChecks.cls", src)[0].metadata["is_test"] is True


def test_long_class_declaration_stays_within_budget():
    decl = "public with sharing class Big implements " + ", ".join(f"Iface{i}" for i in range(40)) + " {"
    body = "\n".join(f"    public void m{i}() {{ System.debug('{'x' * 60}'); }}" for i in range(80))
    chunks = chunk_file("x/classes/Big.cls", decl + "\n" + body + "\n}\n", max_chars=1500, overlap=200)
    assert all(len(c.text) <= 1500 for c in chunks)


def test_code_only_apostrophe_in_comment_does_not_corrupt_state():
    code, in_block = _code_only("/* broker's rate */ String s = 'ok'; if (a) {", False)
    assert in_block is False
    assert code.count("{") == 1


def test_classify_edge_cases():
    assert classify("x/aura")["kind"] == "aura"
    assert classify("x/aura")["component"] == "aura"
    assert classify("force-app/main/default/lwc/README.md")["kind"] == "doc"
    assert classify("force-app/main/default/aura/README.md")["kind"] == "doc"


def test_split_apex_header_ignores_block_comment_without_stars():
    src = "/*\n  This class handles payouts.\n*/\npublic with sharing class PayoutService {\n  void a() {}\n}\n"
    header, _ = split_apex(src)
    assert header.startswith("public with sharing class PayoutService")


def test_split_markdown_ignores_headings_inside_fenced_code():
    md = "# Title\n\n```bash\n# shell comment\necho hi\n```\n\n## Next\n\nBody\n"
    parts = split_markdown(md)
    assert len(parts) == 2
    assert "# shell comment" in parts[0]
    assert parts[1].startswith("## Next")


def test_chunk_file_clamps_overlap_and_respects_max_chars():
    src = "public class LongNameService {\n" + "    Integer x = 1;\n" * 40 + "}\n"
    chunks = chunk_file("force-app/main/default/classes/LongNameService.cls", src, max_chars=450, overlap=400)
    assert all(len(c.text) <= 450 for c in chunks)
    long_line = "a" * 1000
    chunks2 = chunk_file("force-app/main/default/classes/LongNameService.cls",
                         f"public class LongNameService {{\n    String s = '{long_line}';\n}}\n",
                         max_chars=450, overlap=400)
    assert all(len(c.text) <= 450 for c in chunks2)


def test_is_excluded_dir():
    f = PathFilter(DEFAULT_INCLUDE, [*DEFAULT_EXCLUDE, "**/single/*"])
    assert f.is_excluded_dir("rag")
    assert f.is_excluded_dir("force-app/main/default/node_modules")
    assert f.is_excluded_dir(".git")
    assert not f.is_excluded_dir("force-app/main/default/classes")
    assert not f.is_excluded_dir("single")


def test_settings_validation():
    with pytest.raises(ValueError, match="TABLE_PREFIX"):
        Settings(table_prefix="a" * 37)
    with pytest.raises(ValueError, match="EMBEDDING_BATCH_SIZE"):
        Settings(embedding_batch_size=0)
    with pytest.raises(ValueError, match="EMBEDDING_MAX_RETRIES"):
        Settings(embedding_max_retries=-1)
    with pytest.raises(ValueError, match="HNSW_EF_SEARCH"):
        Settings(hnsw_ef_search=1001)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP_CHARS"):
        Settings(chunk_max_chars=100, chunk_overlap_chars=100)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP_CHARS"):
        Settings(chunk_overlap_chars=-1)
