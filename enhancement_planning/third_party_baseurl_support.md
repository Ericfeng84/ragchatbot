# 第三方BaseURL支持增强计划

## 概述

本文档描述了为RAG聊天机器人系统添加第三方API端点支持的实施计划，允许用户使用自定义的Anthropic兼容API端点，而不仅限于官方Anthropic API。

## 目标

- 支持自定义Anthropic兼容的API端点
- 保持与现有系统的兼容性
- 提供灵活的配置选项
- 支持代理和中转服务

## 实施计划

### 1. 配置文件修改

#### 1.1 修改 `backend/config.py`

在Config类中添加API基础URL配置：

```python
@dataclass
class Config:
    """Configuration settings for the RAG system"""
    # Anthropic API settings
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL: str = "claude-sonnet-4-20250514"
    ANTHROPIC_BASE_URL: str = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")  # 新增
    
    # 其他配置保持不变...
```

#### 1.2 修改 `.env.example`

添加新的环境变量：

```bash
# Copy this file to .env and add your actual API key
ANTHROPIC_API_KEY=your-anthropic-api-key-here
ANTHROPIC_BASE_URL=https://api.anthropic.com  # 新增
```

### 2. AI生成器修改

#### 2.1 修改 `backend/ai_generator.py`

更新AIGenerator类的初始化方法，支持自定义base_url：

```python
def __init__(self, api_key: str, model: str, base_url: str = None):
    # 构建客户端参数
    client_params = {"api_key": api_key}
    if base_url:
        client_params["base_url"] = base_url
    
    self.client = anthropic.Anthropic(**client_params)
    self.model = model
    
    # 其他代码保持不变...
```

### 3. RAG系统修改

#### 3.1 修改 `backend/rag_system.py`

更新RAGSystem类中AIGenerator的初始化：

```python
def __init__(self, config):
    self.config = config
    
    # Initialize core components
    self.document_processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    self.vector_store = VectorStore(config.CHROMA_PATH, config.EMBEDDING_MODEL, config.MAX_RESULTS)
    
    # 传递base_url参数给AIGenerator
    self.ai_generator = AIGenerator(
        config.ANTHROPIC_API_KEY, 
        config.ANTHROPIC_MODEL,
        config.ANTHROPIC_BASE_URL
    )
    
    # 其他代码保持不变...
```


