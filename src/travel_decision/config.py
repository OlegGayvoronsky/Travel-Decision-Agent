from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DEEPSEEK_API_KEY: str
    llm_name: str | None = "deepseek-flash"
    llm_url: str | None = "https://api.deepseek.com"
    mcp_url: str | None = "https://mcp.tutu.ru/mcp"
    
    
    model_config = {"env_file": ".env"}

settings = Settings()