$env:OLLAMA_LLM_LIBRARY = "vulkan"
$env:OLLAMA_VULKAN = "1"
$env:OLLAMA_MODELS = "C:\Users\Arjun YS"
$env:OLLAMA_HOST = "127.0.0.1:11434"
$env:OLLAMA_CONTEXT_LENGTH = "2048"
$env:OLLAMA_NUM_PARALLEL = "1"

& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve
