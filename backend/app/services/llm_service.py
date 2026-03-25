"""LLM 初始化服务（支持 Azure OpenAI、火山引擎 DeepSeek、Google Gemini）。"""

from __future__ import annotations

import os
from typing import Optional

from langchain_openai import AzureChatOpenAI, ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

def _get_azure_llm(streaming: bool = False, t=0) -> Optional[AzureChatOpenAI]:
    """构建 Azure OpenAI 的 LangChain 客户端。"""

    api_key = os.getenv("AZURE_API_KEY")
    endpoint = os.getenv("AZURE_ENDPOINT")
    api_version = os.getenv("AZURE_API_VERSION", "2024-12-01-preview")
    deployment = os.getenv("AZURE_DEPLOYMENT_NAME")

    if not (api_key and endpoint and deployment):
        return None

    return AzureChatOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version=api_version,
        azure_deployment=deployment,
        temperature=t,
        streaming=streaming,
    )


def _get_volcengine_llm(streaming: bool = False, t=0.0) -> Optional[ChatOpenAI]:
    """构建火山引擎（ARK/DeepSeek）OpenAI 兼容客户端。"""

    api_key = os.getenv("ARK_API_KEY")
    endpoint_id = os.getenv("ARK_MODEL_ENDPOINT")
    # 火山方舟 OpenAI 兼容网关；若后续有私有网关可通过环境变量覆盖。
    base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")

    if not (api_key and endpoint_id):
        return None

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=endpoint_id,
        temperature=t,
        streaming=streaming,
    )


def _get_gemini_llm(streaming: bool = False, t=0) -> Optional[ChatOpenAI]:
    """构建 Google Gemini 的 OpenAI 兼容客户端（通过 generativelanguage 网关）。

    Gemini 原生支持多模态（图片+文字），是图片分析的首选。
    """

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("no gemini key")

    model = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")

    return ChatGoogleGenerativeAI(
        api_key=api_key,
        model=model,
        temperature=t,
        streaming=streaming,
    )


def get_llm(streaming: bool = False, t=0.0, provider="volcengine"):
    """LLM 工厂函数。

    根据 ACTIVE_LLM_PROVIDER 选择：
    - azure
    - volcengine
    - gemini
    """
    if not provider:
        provider = os.getenv("ACTIVE_LLM_PROVIDER", "azure").strip().lower()

    if provider == "azure":
        return _get_azure_llm(streaming=streaming, t=t)
    if provider == "volcengine":
        return _get_volcengine_llm(streaming=streaming, t=t)
    if provider == "gemini":
        return _get_gemini_llm(streaming=streaming, t=t)
    return None


def get_multimodal_llm(streaming: bool = False):
    """获取支持多模态（图片+文字）的 LLM。

    优先返回 Gemini（原生多模态），其次 Azure GPT（如 gpt-4o），
    最后回退到当前 ACTIVE_LLM_PROVIDER。
    """

    # 1) 优先 Gemini（原生多模态）
    gemini = _get_gemini_llm(streaming=streaming)
    if gemini:
        return gemini

    # 2) 其次 Azure（gpt-4o 等支持 Vision）
    azure = _get_azure_llm(streaming=streaming)
    if azure:
        return azure

    # 3) 回退到当前 provider
    return get_llm(streaming=streaming)


def init_llm():
    """兼容旧调用入口。"""

    return get_llm(streaming=False)

