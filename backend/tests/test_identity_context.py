from __future__ import annotations

from pathlib import Path

import pytest
from novelcast.db import ProjectDatabase
from novelcast.ingest import split_chapters
from novelcast.pipeline import (
    ChapterCharacterSelection,
    CharacterCardEvolutionReview,
    CharacterCardProposal,
    CharacterIdentityAudit,
    CharacterSeed,
    IdentityAudit,
    IdentityEvidencePlan,
    IdentityEvidenceProbe,
    IdentitySeed,
    UnresolvedCharacterMention,
    _apply_character_evolution_decisions,
    _apply_identity_audit,
    _canonicalize_plan_speakers,
    _chapter_source_evidence,
    _context_package,
    _extra_character_cards,
    _identity_evidence_context,
    _identity_semantic_evidence_context,
    _identity_voice_presentation,
    _match_existing_character,
    _match_existing_identity,
    _merge_character_seeds_by_alias,
    _merge_generated_character_cards,
    _stabilize_character_evolution_review,
    _stage_character_card_evolution,
    _voice_design_description,
)
from novelcast.schemas import (
    AdaptationMode,
    ChapterPlan,
    CharacterCard,
    CharacterIdentity,
    DialogueLine,
    Scene,
    VoiceProfile,
)
from pydantic import ValidationError


def test_voice_design_uses_only_active_identity_acoustic_fields() -> None:
    girl = CharacterIdentity(
        id="identity-girl",
        name="伊芙（少女身体）",
        identity_type="embodied",
        presentation="女性",
        voice_direction="年轻女性声音，随成长逐渐成熟",
        description="这具身体里保留着三十多岁男人的前世记忆",
    )
    former_self = CharacterIdentity(
        id="identity-former-self",
        name="男性上班族（前世）",
        identity_type="inner_self",
        presentation="男性",
        voice_direction="三十多岁成年男性，低沉克制",
    )
    character = CharacterCard(
        id="eve",
        name="伊芙",
        description="原为三十多岁男性上班族，后成为十四五岁少女",
        age_impression="三十多岁男性",
        vocal_range="低音男声",
        forbidden_traits=["少女声线"],
        pace="中速",
        identities=[girl, former_self],
    )

    prompt = _voice_design_description(character, "zh-CN", girl)

    assert _identity_voice_presentation(girl) == "young_female"
    assert "当前发声身份（最高优先级）：少女或年轻女性" in prompt
    assert "年轻女性声音，随成长逐渐成熟" in prompt
    assert "原为三十多岁男性上班族" not in prompt
    assert "保留着三十多岁男人的前世记忆" not in prompt
    assert "年龄感：三十多岁男性" not in prompt
    assert "避免：少女声线" not in prompt


def test_voice_presentation_never_falls_back_to_narrative_biography() -> None:
    identity = CharacterIdentity(
        id="identity-unknown",
        name="伊芙",
        description="前世是男性，现在是女性身体",
    )

    assert _identity_voice_presentation(identity) is None


def test_current_chapter_evidence_reveals_identity_without_future_spoilers(
    tmp_path: Path,
) -> None:
    database = ProjectDatabase(tmp_path / "identity.sqlite3", "project-identity")
    chapters = split_chapters(
        "第1章\n\n伊芙在雪山醒来。\n\n"
        "第2章\n\n伊芙记得自己曾是三十多岁的男性上班族。\n\n"
        "第3章\n\n伊芙继续向南旅行。",
        project_id="project-identity",
        source_label="book.txt",
        fallback_title="身份测试",
    )
    database.insert_chapters(chapters)
    character = CharacterCard(
        id="character-eve",
        name="伊芙",
        role="protagonist",
        identities=[
            CharacterIdentity(
                id="eve-embodied",
                name="伊芙（少女）",
                identity_type="embodied",
                active_from_chapter=1,
                revealed_in_chapter=1,
                evidence_refs=["chapter:1"],
            ),
            CharacterIdentity(
                id="eve-inner",
                name="伊芙（男性前世意识）",
                identity_type="inner_self",
                active_from_chapter=2,
                revealed_in_chapter=29,
                evidence_refs=["chapter:2", "chapter:29"],
            ),
            CharacterIdentity(
                id="eve-future",
                name="尚未揭示的身份",
                identity_type="historical",
                active_from_chapter=2,
                revealed_in_chapter=30,
                evidence_refs=["chapter:30"],
            ),
        ],
    )

    context = _context_package(chapters[1], chapters, [character], database)
    identities = context["characters"][0]["identities"]
    assert {identity["id"] for identity in identities} == {
        "eve-embodied",
        "eve-inner",
    }


def test_identity_seed_type_is_schema_constrained() -> None:
    with pytest.raises(ValidationError):
        IdentitySeed(name="伊芙", identity_type="unspecified")


def test_duplicate_character_cards_merge_aliases_and_identity_evidence() -> None:
    first = CharacterCard(
        id="character-eve",
        name="伊芙",
        aliases=["伊芙·哈维因"],
        role="supporting",
        identities=[
            CharacterIdentity(
                id="eve-inner",
                name="男性前世意识",
                identity_type="inner_self",
                revealed_in_chapter=29,
                evidence_refs=["chapter:29"],
            )
        ],
    )
    second = CharacterCard(
        id="character-eve",
        name="伊芙",
        aliases=["伊芙特罗娜"],
        role="protagonist",
        identities=[
            CharacterIdentity(
                id="eve-inner",
                name="男性前世意识",
                identity_type="inner_self",
                revealed_in_chapter=2,
                evidence_refs=["chapter:2"],
            ),
            CharacterIdentity(
                id="eve-embodied",
                name="少女身体",
                identity_type="embodied",
                revealed_in_chapter=1,
                evidence_refs=["chapter:1"],
            ),
        ],
    )

    merged = _merge_generated_character_cards(first, second)

    assert merged.role == "protagonist"
    assert merged.aliases == ["伊芙·哈维因", "伊芙特罗娜"]
    assert {identity.id for identity in merged.identities} == {
        "eve-inner",
        "eve-embodied",
    }
    inner = next(identity for identity in merged.identities if identity.id == "eve-inner")
    assert inner.revealed_in_chapter == 2
    assert inner.evidence_refs == ["chapter:29", "chapter:2"]


def test_explicit_canonical_aliases_merge_character_seeds() -> None:
    merged = _merge_character_seeds_by_alias(
        [
            CharacterSeed(
                name="哈维因（洛德）",
                aliases=["洛德·哈维因"],
                identities=[IdentitySeed(name="洛德·哈维因", evidence_refs=["chapter:31"])],
            ),
            CharacterSeed(
                name="洛德·哈维因",
                aliases=["哈维因"],
                identities=[IdentitySeed(name="洛德·哈维因", evidence_refs=["chapter:1"])],
            ),
        ]
    )

    assert len(merged) == 1
    assert merged[0].name == "洛德·哈维因"
    assert "哈维因（洛德）" in merged[0].aliases
    assert merged[0].identities[0].evidence_refs == ["chapter:31", "chapter:1"]


def test_identity_audit_replaces_only_reviewed_character_identities() -> None:
    protagonist = CharacterSeed(
        name="伊芙特罗娜",
        identities=[
            IdentitySeed(
                name="伊芙（男性前世）",
                identity_type="inner_self",
                revealed_in_chapter=29,
                evidence_refs=["chapter:29"],
            )
        ],
    )
    supporting = CharacterSeed(
        name="哈维因",
        identities=[IdentitySeed(name="哈维因", revealed_in_chapter=1)],
    )
    audit = IdentityAudit(
        characters=[
            CharacterIdentityAudit(
                character_name="伊芙特罗娜",
                identities=[
                    IdentitySeed(
                        name="伊芙（男性前世）",
                        identity_type="inner_self",
                        active_from_chapter=1,
                        revealed_in_chapter=2,
                        evidence_refs=["chapter:2"],
                    )
                ],
            )
        ]
    )

    reviewed = _apply_identity_audit([protagonist, supporting], audit)

    assert reviewed[0].identities[0].revealed_in_chapter == 2
    assert reviewed[0].identities[0].evidence_refs == ["chapter:2"]
    assert reviewed[1] is supporting


def test_identity_agent_fixed_string_evidence_prefers_earliest_chapter(
    tmp_path: Path,
) -> None:
    database = ProjectDatabase(tmp_path / "evidence.sqlite3", "project-evidence")
    chapters = split_chapters(
        "第1章\n\n少女在雪山醒来。\n\n"
        "第2章\n\n她记得自己曾是一个三十多岁的男人，一个普通上班族。\n\n"
        "第3章\n\n她继续旅行。\n\n"
        "第4章\n\n多年后，她在梦里再次看见那个普通上班族。",
        project_id="project-evidence",
        source_label="book.txt",
        fallback_title="检索测试",
    )
    database.insert_chapters(chapters)
    plan = IdentityEvidencePlan(
        probes=[
            IdentityEvidenceProbe(
                character_name="伊芙",
                identity_name="男性前世意识",
                query="普通上班族",
            )
        ]
    )

    evidence = _identity_evidence_context(database, plan)

    assert evidence
    assert evidence[0]["chapter"] == 2
    assert "普通上班族" in evidence[0]["excerpt"]


def test_identity_agent_semantic_evidence_preserves_probe_assignment() -> None:
    class SemanticDatabase:
        def search_hybrid(
            self, query: str, vector: list[float], limit: int
        ) -> list[dict[str, object]]:
            assert query == "三十多岁男性"
            assert vector == [1.0, 0.0]
            assert limit == 8
            return [
                {
                    "ref_id": "ref-2",
                    "chapter_id": "chapter-2",
                    "chapter_ordinal": 2,
                    "chapter_title": "秃子与胖子",
                    "text": "她曾是一个三十多岁的男人，一个普通上班族。",
                    "score": 0.9,
                }
            ]

    plan = IdentityEvidencePlan(
        probes=[
            IdentityEvidenceProbe(
                character_name="伊芙特罗娜",
                identity_name="伊芙（男性前世）",
                query="三十多岁男性",
            )
        ]
    )

    evidence = _identity_semantic_evidence_context(
        SemanticDatabase(),  # type: ignore[arg-type]
        plan,
        [[1.0, 0.0]],
    )

    assert evidence[0]["channel"] == "semantic"
    assert evidence[0]["chapter"] == 2
    assert evidence[0]["identity_name"] == "伊芙（男性前世）"


def test_existing_character_and_identity_ids_survive_display_name_changes() -> None:
    existing = CharacterCard(
        id="character-eve-stable",
        name="伊芙特罗娜",
        aliases=["伊芙·哈维因", "伊芙"],
        role="protagonist",
        identities=[
            CharacterIdentity(
                id="identity-inner-stable",
                name="伊芙（男性前世）",
                identity_type="inner_self",
                active_from_chapter=29,
            )
        ],
    )
    incoming = CharacterSeed(
        name="伊芙·哈维因",
        aliases=["伊芙特罗娜"],
        role="protagonist",
        identities=[
            IdentitySeed(
                name="男性上班族（前世）",
                identity_type="inner_self",
                active_from_chapter=2,
            )
        ],
    )

    matched_character = _match_existing_character(incoming, [existing], set())
    matched_identity = _match_existing_identity(incoming.identities[0], matched_character, set())

    assert matched_character is existing
    assert matched_identity is existing.identities[0]


def test_chapter_entity_link_can_reveal_unnamed_speaking_creature(
    tmp_path: Path,
) -> None:
    database = ProjectDatabase(tmp_path / "linking.sqlite3", "project-linking")
    chapters = split_chapters(
        "第1章\n\n旅人进入山中。\n\n"
        "第2章\n\n一只鸟落在石头上，开口与旅人争论。\n\n"
        "第3章\n\n众人离开。",
        project_id="project-linking",
        source_label="book.txt",
        fallback_title="实体链接测试",
    )
    database.insert_chapters(chapters)
    bird = CharacterCard(
        id="character-bird",
        name="姬弦",
        aliases=["火鸟"],
        role="supporting",
        identities=[
            CharacterIdentity(
                id="bird-default",
                name="姬弦",
                identity_type="default",
                active_from_chapter=7,
                revealed_in_chapter=7,
            )
        ],
    )

    context = _context_package(
        chapters[1],
        chapters,
        [bird],
        database,
        selected_identities={bird.id: {"bird-default"}},
    )

    assert context["characters"][0]["id"] == bird.id
    assert context["characters"][0]["identities"][0]["id"] == "bird-default"


def test_fixed_extra_voice_pool_has_stable_ids() -> None:
    extras = _extra_character_cards("qwen3-tts", {})

    assert {card.id for card in extras} == {
        "extra-male",
        "extra-female",
        "extra-neutral",
    }
    assert all(card.role == "extra" for card in extras)
    assert all(card.identities[0].voice_profile for card in extras)


def test_dynamic_character_card_addition_is_staged_with_source_evidence() -> None:
    chapter = split_chapters(
        "第1章\n\n露西推门而入，对众人报上姓名。",
        project_id="project-dynamic-add",
        source_label="book.txt",
        fallback_title="动态角色",
    )[0]
    evidence_ref = chapter.source_refs[0].id
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="add",
                mention="露西",
                name="露西",
                role="supporting",
                description="新到访的信使",
                evidence_refs=[evidence_ref],
                confidence=0.96,
                reason="具名且有独立说话行为",
            )
        ]
    )

    staged, changes, issues = _stage_character_card_evolution(
        review,
        chapter=chapter,
        characters=[],
        provider_id="qwen3-tts",
    )

    assert not issues
    assert len(staged) == len(changes) == 1
    assert changes[0].action == "add"
    assert changes[0].evidence_refs == [evidence_ref]
    assert staged[0].identities[0].voice_profile is not None


def test_dynamic_character_update_preserves_stable_ids_and_locked_voice() -> None:
    chapter = split_chapters(
        "第2章\n\n伊芙承认自己曾以伊芙特罗娜之名生活。",
        project_id="project-dynamic-update",
        source_label="book.txt",
        fallback_title="身份补充",
    )[0]
    locked_voice = VoiceProfile(
        id="voice-eve-locked",
        provider_id="qwen3-tts",
        seed=42,
        approved=True,
    )
    existing = CharacterCard(
        id="character-eve-stable",
        name="伊芙",
        aliases=["伊芙·哈维因"],
        role="protagonist",
        identities=[
            CharacterIdentity(
                id="identity-eve-current",
                name="伊芙",
                identity_type="embodied",
                voice_profile=locked_voice,
            )
        ],
        voice_profile=locked_voice,
        revision=4,
    )
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="update",
                mention="伊芙特罗娜",
                target_character_id=existing.id,
                name="伊芙",
                aliases=["伊芙特罗娜"],
                role="protagonist",
                identities=[
                    IdentitySeed(
                        name="伊芙特罗娜（过往）",
                        aliases=["伊芙特罗娜"],
                        identity_type="historical",
                        evidence_refs=[chapter.source_refs[0].id],
                    )
                ],
                evidence_refs=[chapter.source_refs[0].id],
                confidence=0.98,
                reason="原文明示为同一核心人物的过往身份",
            )
        ]
    )

    staged, changes, issues = _stage_character_card_evolution(
        review,
        chapter=chapter,
        characters=[existing],
        provider_id="qwen3-tts",
    )

    assert not issues
    assert changes[0].action == "update"
    assert changes[0].base_revision == 4
    assert staged[0].id == existing.id
    assert staged[0].voice_profile == locked_voice
    assert staged[0].identities[0].id == "identity-eve-current"
    assert staged[0].identities[0].voice_profile == locked_voice
    assert any(identity.identity_type == "historical" for identity in staged[0].identities)


def test_dynamic_character_conflict_is_not_staged() -> None:
    chapter = split_chapters(
        "第1章\n\n门外的人自称灰鸦。",
        project_id="project-dynamic-conflict",
        source_label="book.txt",
        fallback_title="冲突角色",
    )[0]
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="add",
                mention="灰鸦",
                name="灰鸦",
                evidence_refs=[chapter.source_refs[0].id],
                confidence=0.7,
                conflicts=["可能是既有角色的伪装身份"],
            )
        ]
    )

    staged, changes, issues = _stage_character_card_evolution(
        review,
        chapter=chapter,
        characters=[],
        provider_id="qwen3-tts",
    )

    assert not staged
    assert not changes
    assert issues[0].code == "character_card_conflict"


def test_structured_extra_decision_closes_unresolved_entity() -> None:
    extra = _extra_character_cards("qwen3-tts", {})[0]
    selection = ChapterCharacterSelection(
        unresolved_mentions=[
            UnresolvedCharacterMention(
                mention="守卫",
                source_refs=["ref-guard"],
                suggested_extra_id=extra.id,
            )
        ]
    )
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="reuse_extra",
                mention="守卫",
                target_character_id=extra.id,
                evidence_refs=["ref-guard"],
                confidence=1.0,
                reason="单次未具名说话角色",
            )
        ]
    )

    resolved = _apply_character_evolution_decisions(selection, review, [extra])

    assert not resolved.unresolved_mentions
    assert resolved.links[0].character_id == extra.id


def test_missing_cards_stabilize_to_add_or_fixed_extra() -> None:
    selection = ChapterCharacterSelection(
        unresolved_mentions=[
            UnresolvedCharacterMention(
                mention="老管家莫瓦",
                description="有姓名的管家",
                source_refs=["ref-butler"],
                likely_recurring=True,
                suggested_extra_id="extra-male",
            ),
            UnresolvedCharacterMention(
                mention="车夫",
                source_refs=["ref-driver"],
                likely_recurring=False,
                suggested_extra_id="extra-male",
            ),
        ]
    )
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="needs_review",
                mention="老管家莫瓦",
                evidence_refs=["ref-butler"],
                confidence=0.9,
                reason="现有角色卡无此角色",
            ),
            CharacterCardProposal(
                action="needs_review",
                mention="车夫",
                evidence_refs=["ref-driver"],
                reason="未具名，仅一次",
            ),
        ]
    )

    stabilized = _stabilize_character_evolution_review(review, selection)

    assert stabilized.proposals[0].action == "add"
    assert stabilized.proposals[0].name == "老管家莫瓦"
    assert stabilized.proposals[1].action == "reuse_extra"
    assert stabilized.proposals[1].target_character_id == "extra-male"


def test_character_stabilization_keeps_explicit_conflicts_for_review() -> None:
    selection = ChapterCharacterSelection(
        unresolved_mentions=[
            UnresolvedCharacterMention(
                mention="谜样旅客",
                source_refs=["ref-traveler"],
                likely_recurring=True,
            )
        ]
    )
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="needs_review",
                mention="谜样旅客",
                evidence_refs=["ref-traveler"],
                confidence=0.9,
                conflict_type="identity_ambiguity",
                conflicts=["可能是两个已有角色之一"],
            )
        ]
    )

    stabilized = _stabilize_character_evolution_review(review, selection)

    assert stabilized.proposals[0].action == "needs_review"
    assert stabilized.proposals[0].conflict_type == "identity_ambiguity"
    assert stabilized.proposals[0].conflicts


def test_missing_card_note_is_not_treated_as_identity_conflict() -> None:
    selection = ChapterCharacterSelection(
        unresolved_mentions=[
            UnresolvedCharacterMention(
                mention="护卫们",
                source_refs=["ref-guards"],
                likely_recurring=False,
                suggested_extra_id="extra-male",
            )
        ]
    )
    review = CharacterCardEvolutionReview(
        proposals=[
            CharacterCardProposal(
                action="needs_review",
                mention="护卫们",
                evidence_refs=["ref-guards"],
                confidence=0.9,
                conflict_type="none",
                conflicts=["现有角色卡无此角色，且仅出现一次"],
            )
        ]
    )

    stabilized = _stabilize_character_evolution_review(review, selection)

    assert stabilized.proposals[0].action == "reuse_extra"
    assert stabilized.proposals[0].target_character_id == "extra-male"
    assert stabilized.proposals[0].conflicts == []


def test_chapter_source_evidence_preserves_ref_order() -> None:
    chapter = split_chapters(
        "第1章\n\n第一段。\n\n第二段。\n\n第三段。",
        project_id="project-source-order",
        source_label="book.txt",
        fallback_title="证据顺序",
    )[0]

    evidence = _chapter_source_evidence(chapter)

    assert [item["source_ref"] for item in evidence["source_refs"]] == [
        ref.id for ref in chapter.source_refs
    ]
    assert [item["ordinal"] for item in evidence["source_refs"]] == sorted(
        ref.ordinal for ref in chapter.source_refs
    )


def test_voiceover_keeps_real_character_and_historical_identity() -> None:
    author = CharacterCard(
        id="character-author",
        name="伊芙",
        identities=[
            CharacterIdentity(
                id="identity-current",
                name="伊芙（当前）",
                identity_type="embodied",
            ),
            CharacterIdentity(
                id="identity-past",
                name="伊芙特罗娜（过往）",
                identity_type="historical",
            ),
        ],
    )
    narrator = CharacterCard(
        id="narrator",
        name="旁白",
        role="narrator",
        identities=[CharacterIdentity(id="narrator-default", name="旁白")],
    )
    plan = ChapterPlan(
        chapter_id="chapter-1",
        title="来信",
        strategy=AdaptationMode.FAITHFUL,
        target_minutes=3,
        synopsis="读到旧信。",
        scenes=[
            Scene(
                id="scene-1",
                title="旧信",
                lines=[
                    DialogueLine(
                        id="line-letter",
                        kind="voiceover",
                        speaker_id="character-author",
                        speaker_name="伊芙",
                        identity_id="missing",
                        identity_name="未知",
                        text="愿你看到这封信时一切安好。",
                        source_refs=["ref-1"],
                    )
                ],
            )
        ],
    )

    line = _canonicalize_plan_speakers(plan, [narrator, author]).scenes[0].lines[0]

    assert line.kind == "voiceover"
    assert line.speaker_id == author.id
    assert line.identity_id == "identity-past"
