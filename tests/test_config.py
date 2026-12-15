from pathlib import Path
from war3_solo_coach.config import AppConfig, load_config


def test_load_config_defaults_and_env_override(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
language: zh
race: undead
profile: profiles/classic_16x9.yaml
vlm:
  provider: openai_compat
  base_url: https://generativelanguage.googleapis.com/v1beta/openai/
  model: gemini-2.0-flash
  api_key_env: WAR3_SOLO_COACH_API_KEY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("WAR3_SOLO_COACH_API_KEY", "test-secret-key")

    cfg = load_config(cfg_file)
    assert isinstance(cfg, AppConfig)
    assert cfg.language == "zh"
    assert cfg.race == "undead"
    assert cfg.vlm.resolve_api_key() == "test-secret-key"
    assert cfg.capture.fps == 2.0
    assert cfg.speech.ttl_seconds == 4.0


def test_direct_api_key_overrides_env(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
vlm:
  api_key: direct-key
  api_key_env: WAR3_SOLO_COACH_API_KEY
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("WAR3_SOLO_COACH_API_KEY", "env-key")

    cfg = load_config(cfg_file)
    assert cfg.vlm.resolve_api_key() == "direct-key"


def test_load_example_config_and_missing_env_returns_empty(monkeypatch):
    monkeypatch.delenv("WAR3_SOLO_COACH_API_KEY", raising=False)
    example_path = Path(__file__).resolve().parent.parent / "config.example.yaml"

    cfg = load_config(example_path)
    assert isinstance(cfg, AppConfig)
    assert cfg.language == "en"
    assert cfg.patch == "1.27"
    assert cfg.race == "undead"
    assert cfg.vlm.provider == "openai_compat"
    assert cfg.vlm.resolve_api_key() == ""
    assert cfg.vlm.extra_body == {}
    assert cfg.speech.tts_engine == "edge"


def test_vlm_extra_body_loaded_from_yaml(tmp_path: Path):
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        """
vlm:
  provider: openai_compat
  base_url: https://open.bigmodel.cn/api/coding/paas/v4
  model: glm-5.4
  api_key_env: ZHIPU_API_KEY
  timeout_seconds: 10.0
  extra_body:
    thinking:
      type: disabled
    max_tokens: 256
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.vlm.model == "glm-5.4"
    assert cfg.vlm.timeout_seconds == 10.0
    assert cfg.vlm.extra_body == {"thinking": {"type": "disabled"}, "max_tokens": 256}
