"""SpatialGym agents — VLM agent protocol and implementations."""

from .api_agent import APIAgent, APIAgentCfg
from .vlm_agent import Conversation, Message, MessageContent, VLMAgent
from .random_agent import RandomAgentCfg, RandomProxyAgent
