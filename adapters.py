"""
Model adapters for HuggingFace transformers.
Handles loading, unloading, and inference for different model types.
"""

import gc
import time
import torch

from PIL import Image

from rich.console import Console
from transformers.utils import logging

from typing import Optional, List, Dict, Any, Union

try:
    from transformers import (
        Qwen3VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor,
        AutoModelForCausalLM,
        AutoTokenizer,
    )
except ImportError:
    pass

logging.disable_progress_bar()
console = Console(log_time=False, log_path=False)


class BaseModelAdapter:
    """Base class for all model adapters."""

    def __init__(
        self, model_path: str, device: str = "cuda", fallback_to_cpu: bool = True
    ):
        """
        Initialize base model adapter.

        Args:
            model_path: Path to model on HuggingFace or local
            device: Target device (cuda or cpu)
            fallback_to_cpu: Whether to fallback to CPU on OOM
        """
        self.model_path = model_path
        self.device = device
        self.fallback_to_cpu = fallback_to_cpu
        self.model = None
        self.is_loaded = False

    def load(self):
        """Load the model into memory."""
        raise NotImplementedError

    def unload(self):
        """Unload the model from memory."""
        if self.model is not None:
            console.log(f"[bold yellow]unloading[/] {self.model_path.lower()}")
            del self.model
            self.model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.is_loaded = False

    def generate(self, *args, **kwargs):
        """Generate output from the model."""
        raise NotImplementedError


class VisionLanguageModelAdapter(BaseModelAdapter):
    """Adapter for Vision-Language Models (VLMs) like Qwen3-VL."""

    def __init__(
        self, model_path: str, device: str = "cuda", fallback_to_cpu: bool = True
    ):
        """
        Initialize VLM adapter.

        Args:
            model_path: Path to model on HuggingFace or local
            device: Target device (cuda or cpu)
            fallback_to_cpu: Whether to fallback to CPU on OOM
        """
        super().__init__(model_path, device, fallback_to_cpu)
        self.processor = None

    def load(self):
        """Load the VLM and its processor."""
        if self.is_loaded:
            return self

        console.log(f"[bold cyan]loading vlm[/] {self.model_path}")

        is_qwen25 = "Qwen2.5" in self.model_path or "ViGoRL" in self.model_path

        try:
            device_map = "auto" if self.device == "cuda" else "cpu"

            if is_qwen25:
                console.log("[dim]detected qwen2.5-vl architecture[/]")
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map=device_map
                )
            else:
                console.log("[dim]detected qwen3-vl architecture[/]")
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map=device_map
                )
        except RuntimeError as e:
            if self.fallback_to_cpu and "out of memory" in str(e).lower():
                console.log("[bold yellow]oom detected, falling back to cpu[/]")
                self.device = "cpu"
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map="cpu"
                )
            else:
                raise
        except Exception as e:
            console.log(f"[bold red]load error:[/] {e}. falling back to automodel.")
            device_map = "auto" if self.device == "cuda" else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype="auto",
                device_map=device_map,
                trust_remote_code=True,
            )

        self.processor = AutoProcessor.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        self.is_loaded = True
        console.log(f"[bold green]ready[/] vlm loaded on {self.device}")
        return self

    def unload(self):
        """Unload the VLM and processor."""
        if self.processor is not None:
            del self.processor
            self.processor = None
        super().unload()

    def generate(
        self,
        images: Union[Image.Image, List[Image.Image]],
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 40960,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
    ) -> str:
        """
        Generate text from image(s) and prompt.

        Args:
            images: Single image or list of images
            prompt: User prompt
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter

        Returns:
            Generated text
        """
        if not self.is_loaded:
            raise RuntimeError("model not loaded. call load() first.")

        messages = []
        if system_prompt:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )

        user_content = []
        if isinstance(images, list):
            for img in images:
                user_content.append({"type": "image", "image": img})
        elif images is not None:
            user_content.append({"type": "image", "image": images})

        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        input_tokens = inputs.input_ids.shape[1]
        console.log(f"[bold blue]inference[/] processing {input_tokens} tokens")

        start = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        duration = time.time() - start

        output_tokens = generated_ids.shape[1] - input_tokens
        tps = output_tokens / duration if duration > 0 else 0
        console.log(
            f"[green]complete[/] {output_tokens} tokens in {duration:.2f}s "
            f"({tps:.1f} t/s)"
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        return output_text


class LanguageModelAdapter(BaseModelAdapter):
    """Adapter for text-only Language Models."""

    def __init__(
        self, model_path: str, device: str = "cuda", fallback_to_cpu: bool = True
    ):
        """
        Initialize LM adapter.

        Args:
            model_path: Path to model on HuggingFace or local
            device: Target device (cuda or cpu)
            fallback_to_cpu: Whether to fallback to CPU on OOM
        """
        super().__init__(model_path, device, fallback_to_cpu)
        self.tokenizer = None

    def load(self):
        """Load the LM and its tokenizer."""
        if self.is_loaded:
            return self

        console.log(f"[bold cyan]loading lm[/] {self.model_path}")

        try:
            device_map = "auto" if self.device == "cuda" else "cpu"
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype="auto",
                device_map=device_map,
                trust_remote_code=True,
            )
        except RuntimeError as e:
            if self.fallback_to_cpu and "out of memory" in str(e).lower():
                console.log("[bold yellow]oom detected, falling back to cpu[/]")
                self.device = "cpu"
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype="auto",
                    device_map="cpu",
                    trust_remote_code=True,
                )
            else:
                raise

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )

        self.is_loaded = True
        console.log(f"[bold green]ready[/] lm loaded on {self.device}")
        return self

    def unload(self):
        """Unload the LM and tokenizer."""
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        super().unload()

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: int = 40960,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
    ) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter

        Returns:
            Generated text
        """
        if not self.is_loaded:
            raise RuntimeError("model not loaded. call load() first.")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        input_tokens = model_inputs.input_ids.shape[1]
        console.log(f"[bold blue]inference[/] processing {input_tokens} tokens")

        start = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                pad_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        duration = time.time() - start

        output_tokens = generated_ids.shape[1] - input_tokens
        tps = output_tokens / duration if duration > 0 else 0
        console.log(
            f"[green]complete[/] {output_tokens} tokens in {duration:.2f}s "
            f"({tps:.1f} t/s)"
        )

        generated_ids = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[
            0
        ]

        return response


class ModelManager:
    """Manages multiple model adapters, loading/unloading as needed."""

    def __init__(self):
        """Initialize model manager."""
        self.adapters: Dict[str, BaseModelAdapter] = {}
        self.current_adapter: Optional[str] = None

    def register(self, name: str, adapter: BaseModelAdapter):
        """
        Register a model adapter.

        Args:
            name: Adapter identifier
            adapter: Model adapter instance
        """
        self.adapters[name] = adapter
        console.log(f"[dim]registered adapter: {name}[/]")

    def get(self, name: str, auto_load: bool = True) -> BaseModelAdapter:
        """
        Get a model adapter, optionally loading it.

        Args:
            name: Adapter identifier
            auto_load: Whether to auto-load the model

        Returns:
            Model adapter instance
        """
        if name not in self.adapters:
            raise KeyError(f"adapter '{name}' not registered")

        adapter = self.adapters[name]

        if auto_load and self.current_adapter and self.current_adapter != name:
            current = self.adapters[self.current_adapter]
            if current.is_loaded:
                current.unload()

        if auto_load and not adapter.is_loaded:
            adapter.load()
            self.current_adapter = name

        return adapter

    def unload_all(self):
        """Unload all adapters."""
        for adapter in self.adapters.values():
            if adapter.is_loaded:
                adapter.unload()
        self.current_adapter = None
