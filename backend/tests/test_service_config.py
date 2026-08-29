from novelcast.schemas import ProjectConfig, ProviderConfig, ProviderKind
from novelcast.service import _upgrade_provider_config


def test_deepseek_provider_upgrade_enforces_current_capabilities() -> None:
    config = ProjectConfig(
        title="测试",
        providers=[
            ProviderConfig(
                id="deepseek",
                kind=ProviderKind.LLM,
                adapter="openai-compatible",
                model="deepseek-chat",
                base_url="https://old.invalid/v1",
                options={
                    "max_input_tokens": 128_000,
                    "max_output_tokens": 8_000,
                    "thinking": "enabled",
                    "custom_option": True,
                },
            )
        ],
    )

    upgraded = _upgrade_provider_config(config)
    provider = upgraded.providers[0]

    assert provider.model == "deepseek-v4-flash"
    assert provider.base_url == "https://api.deepseek.com"
    assert provider.options == {
        "max_input_tokens": 1_000_000,
        "max_output_tokens": 32_000,
        "thinking": "disabled",
        "custom_option": True,
    }


def test_qwen_asr_is_primary_and_whisper_is_disabled() -> None:
    config = ProjectConfig(
        title="测试",
        providers=[
            ProviderConfig(
                id="whisper-large-v3-turbo",
                kind=ProviderKind.ASR,
                adapter="local-audio-http",
                model="mlx-community/whisper-large-v3-turbo-asr-8bit",
                base_url="http://127.0.0.1:17831",
            ),
            ProviderConfig(
                id="qwen3-asr",
                kind=ProviderKind.ASR,
                adapter="local-audio-http",
                model="mlx-community/Qwen3-ASR-1.7B-8bit",
                base_url="http://127.0.0.1:17831",
                options={"fallback": True},
            ),
        ],
    )

    upgraded = _upgrade_provider_config(config)
    providers = {provider.id: provider for provider in upgraded.providers}

    assert providers["whisper-large-v3-turbo"].enabled is False
    assert providers["qwen3-asr"].enabled is True
    assert providers["qwen3-asr"].options["fallback"] is False


def test_music3_upgrade_uses_heartbeat_lease_without_wall_clock_timeout() -> None:
    config = ProjectConfig(
        title="测试",
        providers=[
            ProviderConfig(
                id="minimax-music3-mlx",
                kind=ProviderKind.MUSIC,
                adapter="local-audio-http",
                model="old-music3",
                base_url="http://127.0.0.1:17832",
                options={"request_timeout_seconds": 30},
            )
        ],
    )

    upgraded = _upgrade_provider_config(config).providers[0]

    assert upgraded.options["request_timeout_seconds"] == 0
    assert upgraded.options["supports_request_status"] is True
    assert upgraded.options["supports_cancel_endpoint"] is True
