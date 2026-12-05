"""HTTP 客户端策略：本机服务不继承系统代理，远程端点保持默认行为。"""

import ipaddress
from urllib.parse import urlparse


def is_local_endpoint(url: str) -> bool:
    """判断 URL 是否指向本机或局域网（loopback / RFC1918 / .local）。"""
    hostname = (urlparse(url).hostname or "").strip().lower()
    if hostname == "localhost" or hostname.endswith(".local"):
        return True
    try:
        addr = ipaddress.ip_address(hostname)
        return addr.is_loopback or addr.is_private or addr.is_link_local
    except ValueError:
        return False


def client_options(url: str, timeout) -> dict:
    """返回 httpx.Client 参数；仅本机端点关闭环境代理发现。"""
    return {
        "timeout": timeout,
        "trust_env": not is_local_endpoint(url),
    }
