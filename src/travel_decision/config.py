from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    DEEPSEEK_API_KEY: str | None = None
    llm_name: str = "deepseek-flash"
    llm_url: str = "https://api.deepseek.com"
    # None: не передавать параметры thinking; True/False: включить/выключить режим рассуждений
    llm_thinking: bool | None = None
    llm_timeout: float = 120.0

    mcp_url: str = "https://mcp.tutu.ru/mcp"
    mcp_token: str | None = None
    mcp_timeout: float = 30.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
