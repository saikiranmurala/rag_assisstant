import os
from typing import Optional
try:
    from google import genai
except Exception as e:
    raise RuntimeError("google-genai is required. Install with `pip install google-genai`") from e

class GeminiLLM:
    def __init__(self, model: str = None):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        api_key = os.getenv("GEMINI_API_KEY")
        if api_key:
            self.client = genai.Client(api_key=api_key)
        else:
            # If ADC is available, genai.Client() will use Application Default Credentials
            self.client = genai.Client()

    def invoke(self, prompt: str, max_output_tokens: int = 512) -> str:
        # Use the genai SDK generate_content (text generation)
        # The SDK may change; this is a robust extraction of text.
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            max_output_tokens=max_output_tokens,
        )
        # Try common response shapes
        text = getattr(response, "text", None)
        if text:
            return text
        # Candidates based shape
        if hasattr(response, "candidates") and response.candidates:
            # SDK candidate content attr may differ; attempt common field names
            cand = response.candidates[0]
            if hasattr(cand, "content"):
                return cand.content
            if isinstance(cand, dict) and cand.get("content"):
                return cand.get("content")
        # Fallback to string repr
        return str(response)

def get_gemini_llm(model: Optional[str] = None):
    return GeminiLLM(model=model)
