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

## 使用场景

### 1. 使用代理服务

```bash
ANTHROPIC_API_KEY=your-api-key
ANTHROPIC_BASE_URL=https://your-proxy-service.com/anthropic
```

### 2. 使用AWS Bedrock

```bash
ANTHROPIC_API_KEY=your-aws-credentials
ANTHROPIC_BASE_URL=https://bedrock-runtime.us-east-1.amazonaws.com
```

### 3. 使用Azure OpenAI

```bash
ANTHROPIC_API_KEY=your-azure-api-key
ANTHROPIC_BASE_URL=https://your-resource.openai.azure.com
```

### 4. 使用本地部署的兼容服务

```bash
ANTHROPIC_API_KEY=your-local-api-key
ANTHROPIC_BASE_URL=http://localhost:8080
```

## 高级配置选项

### 1. HTTP客户端自定义

对于需要特殊HTTP配置的场景，可以扩展ai_generator.py：

```python
import httpx
from anthropic import Anthropic, DefaultHttpxClient

def __init__(self, api_key: str, model: str, base_url: str = None, proxy_url: str = None):
    client_params = {"api_key": api_key}
    
    if base_url or proxy_url:
        http_client_params = {}
        if proxy_url:
            http_client_params["proxy"] = proxy_url
        
        client_params["http_client"] = DefaultHttpxClient(**http_client_params)
    
    if base_url:
        client_params["base_url"] = base_url
    
    self.client = anthropic.Anthropic(**client_params)
    self.model = model
```

### 2. 超时配置

```python
def __init__(self, api_key: str, model: str, base_url: str = None, timeout: float = 600.0):
    client_params = {
        "api_key": api_key,
        "timeout": timeout
    }
    
    if base_url:
        client_params["base_url"] = base_url
    
    self.client = anthropic.Anthropic(**client_params)
    self.model = model
```

## 测试计划

### 1. 单元测试

- 测试AIGenerator类是否能正确初始化自定义base_url
- 测试配置文件是否能正确读取环境变量
- 测试RAGSystem是否能正确传递base_url参数

### 2. 集成测试

- 使用模拟API端点测试完整流程
- 测试不同第三方服务的兼容性
- 验证错误处理和回退机制

### 3. 端到端测试

- 使用真实的第三方API服务进行测试
- 验证搜索工具和AI生成的完整工作流程
- 测试会话管理和上下文保持

## 兼容性考虑

### 1. 向后兼容性

- 如果未设置ANTHROPIC_BASE_URL，系统将使用默认的官方API端点
- 现有配置和代码无需修改即可继续工作

### 2. API兼容性

- 确保第三方API端点与Anthropic API格式兼容
- 处理可能的不同响应格式和错误代码

## 安全考虑

### 1. API密钥管理

- 确保自定义API端点的密钥安全存储
- 支持不同的认证机制（API密钥、Bearer token等）

### 2. 网络安全

- 验证HTTPS连接
- 支持自定义CA证书
- 处理代理认证

## 错误处理

### 1. 连接错误

- 检测自定义端点的可用性
- 提供清晰的错误信息
- 支持自动回退到默认端点

### 2. 认证错误

- 处理不同的认证失败场景
- 提供具体的错误指导

## 部署注意事项

### 1. 环境变量配置

确保在部署环境中正确设置：
- ANTHROPIC_API_KEY
- ANTHROPIC_BASE_URL（可选）

### 2. 网络配置

- 确保防火墙允许访问自定义API端点
- 配置代理设置（如需要）

## 监控和日志

### 1. API调用监控

- 记录使用的API端点
- 监控响应时间和成功率
- 跟踪错误和异常

### 2. 性能监控

- 比较不同API端点的性能
- 监控token使用情况
- 跟踪成本变化

## 实施时间线

1. **第一阶段**（1-2天）：基础配置和AI生成器修改
2. **第二阶段**（1天）：RAG系统集成
3. **第三阶段**（2-3天）：测试和文档完善
4. **第四阶段**（1天）：部署和监控设置

## 风险评估

### 高风险
- 第三方API兼容性问题
- 认证机制差异

### 中风险
- 网络连接问题
- 性能下降

### 低风险
- 配置错误
- 文档不完整

## 成功标准

1. 系统能够成功连接和使用自定义API端点
2. 保持与现有功能的完全兼容性
3. 提供清晰的错误信息和配置指导
4. 通过所有测试用例
5. 完整的文档和部署指南

## 后续增强

1. 支持多个API端点的负载均衡
2. 动态API端点切换
3. API端点健康检查
4. 更详细的配置选项