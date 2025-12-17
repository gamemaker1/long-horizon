import os
import gc
import re
import json
import time

import torch

from PIL import Image
from rich.console import Console
from transformers.utils import logging

try:
    from transformers import (
        Qwen3VLForConditionalGeneration, 
        Qwen2_5_VLForConditionalGeneration,
        AutoProcessor, 
        AutoModelForCausalLM,
        AutoTokenizer
    )
except ImportError:
    pass

logging.disable_progress_bar()
console = Console(log_time=False, log_path=False)

class VLMRunner:
    """
    Handles model-specific logic for the Vision Language Model.
    """
    def __init__(self, model_path, device="cuda"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None

    def load(self):
        if self.model is None:
            console.log(f"[bold cyan]loading vlm[/] {self.model_path.lower()}")
            
            is_qwen25 = "Qwen2.5" in self.model_path or "ViGoRL" in self.model_path
            try:
                if is_qwen25:
                    console.log("[dim]detected qwen2.5-vl architecture[/]")
                    self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                        self.model_path, dtype="auto", device_map="auto"
                    )
                else:
                    console.log("[dim]assuming qwen3-vl architecture[/]")
                    self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                        self.model_path, dtype="auto", device_map="auto"
                    )
            except Exception as e:
                console.log(f"[bold red]load error:[/ {e}. falling back to automodel.")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path, torch_dtype="auto", device_map="auto", trust_remote_code=True
                )

            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            console.log(f"[bold green]ready[/] vlm loaded on {self.device}")
        
        return self

    def unload(self):
        if self.model is not None:
            console.log(f"[bold yellow]unloading vlm[/] {self.model_path.lower()}")
            del self.model
            del self.processor
            gc.collect()
            torch.cuda.empty_cache()
            self.model = None
            self.processor = None

    def generate(self, image, prompt, system_prompt=None, max_tokens=40960):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        
        user_content = []
        if image:
            user_content.append({"type": "image", "image": image})
        user_content.append({"type": "text", "text": prompt})
        messages.append({"role": "user", "content": user_content})

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.model.device)
        
        input_tokens = inputs.input_ids.shape[1]
        
        console.log(f"[bold blue]inference[/] processing {input_tokens} tokens")
        start = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                top_p=0.95,
                top_k=20
            )
        duration = time.time() - start

        output_tokens = generated_ids.shape[1] - input_tokens
        tps = output_tokens / duration
        console.log(f"[green]complete[/] {output_tokens} tokens generated in {duration:.2f}s ({tps:.1f} t/s)")

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        return output_text

class JudgeRunner:
    """
    Handles the verification model logic using AtlaAI/Selene.
    """
    def __init__(self, model_id="AtlaAI/Selene-1-Mini-Llama-3.1-8B", device="cpu"):
        self.model_id = model_id
        self.device = device
        self.model = None
        self.tokenizer = None

    def load(self):
        if self.model is None:
            console.log(f"[bold cyan]loading judge[/] {self.model_id.lower()}")
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, device_map="cpu" if self.device == "cpu" else "auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            console.log(f"[bold green]ready[/] judge loaded on {self.device}")
        return self

    def unload(self):
        if self.model is not None:
            console.log(f"[bold yellow]unloading judge[/] {self.model_id.lower()}")
            del self.model
            del self.tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            self.model = None
            self.tokenizer = None

    def evaluate(self, task, system_instructions, output_to_verify, stage_name):
        eval_prompt = (
            f"You are a strict quality control judge for a robotic pipeline.\n"
            f"Your goal is to verify if the Agent followed its specific instructions.\n\n"
            f"### STAGE: {stage_name}\n\n"
            f"### INSTRUCTIONS GIVEN TO AGENT:\n"
            f"{system_instructions}\n\n"
            f"### USER TASK:\n"
            f"{task}\n\n"
            f"### AGENT OUTPUT TO EVALUATE:\n"
            f"{output_to_verify}\n\n"
            f"### JUDGMENT CRITERIA:\n"
            f"1. Did the agent follow the formatting rules (e.g., specific XML tags, JSON format) defined in the INSTRUCTIONS?\n"
            f"2. Is the content logically sound and relevant to the TASK?\n"
            f"3. Did the agent ignore any negative constraints (e.g., 'do not include...')?\n\n"
            f"Respond with exactly 'VERDICT: PASS' or 'VERDICT: FAIL', "
            f"followed by a concise explanation of specific instruction violations if any."
        )

        messages = [{"role": "user", "content": eval_prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                pad_token_id=self.tokenizer.eos_token_id,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.2
            )
        
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        console.log(f"[bold yellow]judged[/] [dim]{response.replace("\n\n", "... ")[:42].lower()}[/]")
        
        passed = "VERDICT: PASS" in response
        return passed, response

class RoboticPipeline:
    def __init__(self, config, output_dir="runs"):
        self.config = config
        self.runners = {}
        self.judge = JudgeRunner()
        self.session_id = time.strftime("%Y%m%d%H%M%S")
        self.base_dir = os.path.join(output_dir, self.session_id)
        os.makedirs(self.base_dir, exist_ok=True)
        
        console.log(f"[bold]session[/] {self.base_dir}")
        self.original_image = None

    def _get_runner(self, stage_name):
        path = self.config[stage_name]
        if path not in self.runners:
            self.runners[path] = VLMRunner(path)
        return self.runners[path].load()

    def _extract_tags(self, tag, text):
        pattern = f"<{tag}>\\s*({{.*?}})\\s*</{tag}>"
        matches = re.findall(pattern, text, re.DOTALL)
        results = []
        for m in matches:
            try:
                results.append(json.loads(m))
            except json.JSONDecodeError:
                pass
        return results

    def _save_log(self, stage, data, attempt):
        filename = f"{stage}_attempt_{attempt}.json"
        with open(os.path.join(self.base_dir, filename), "w") as f:
            json.dump(data, f, indent=2)

    def run_stage(self, stage_name, task, context=None, max_retries=3):
        console.log(f"\n[bold underline]{stage_name}[/]")

        try:
            with open(f"prompts/{stage_name}.md", "r") as f:
                base_system_prompt = f.read()
        except FileNotFoundError:
            base_system_prompt = "You are a helpful robot. Output valid JSON."

        if stage_name == "discovery":
            base_prompt = f"Task: {task}"
        elif stage_name == "planning":
            base_prompt = f"Task: {task}\n\nContext:\n{json.dumps(context, indent=2)}"
        elif stage_name == "execution":
            steps = "\n".join([f"{i+1}. {s.get('description', '')}" for i, s in enumerate(context.get('steps', []))])
            base_prompt = f"Task: {task}\n\nPlan:\n{steps}"

        current_feedback = ""
        final_result = {}

        for attempt in range(1, max_retries + 1):
            console.log(f"[bold yellow]attempt {attempt}/{max_retries}[/]")
            
            current_prompt = base_prompt
            if current_feedback:
                current_prompt += (
                    f"\n\n[PREVIOUS FEEDBACK - PLEASE FIX]:\n{current_feedback}\n"
                    f"Ensure you follow the original system instructions strictly."
                )

            runner = self._get_runner(stage_name)
            output = runner.generate(self.original_image, current_prompt, base_system_prompt)

            self.judge.load()
            passed, judge_response = self.judge.evaluate(
                task=task, 
                system_instructions=base_system_prompt, 
                output_to_verify=output, 
                stage_name=stage_name
            )

            result = {"output": output, "verdict": "PASS" if passed else "FAIL", "feedback": judge_response}

            if stage_name == "discovery":
                result["objects"] = self._extract_tags("object", output)
                result["surfaces"] = self._extract_tags("surface", output)
                console.log(f"[bold magenta]{stage_name}[/] objects found: {len(result['objects'])}")
            elif stage_name == "planning":
                result["steps"] = self._extract_tags("step", output)
                console.log(f"[bold magenta]{stage_name}[/] steps generated: {len(result['steps'])}")
            elif stage_name == "execution":
                result["actions"] = self._extract_tags("action", output)
                console.log(f"[bold magenta]{stage_name}[/] actions generated: {len(result['actions'])}")

            self._save_log(stage_name, result, attempt)

            if passed:
                console.log(f"[bold green]verification passed[/]")
                final_result = result
                break
            else:
                console.log(f"[bold red]verification failed[/]: {judge_response}")
                current_feedback = judge_response
                final_result = result 

        return final_result

    def execute(self, image_path, task):
        self.original_image = Image.open(image_path).convert("RGB")
        self.original_image.save(os.path.join(self.base_dir, "original.jpg"))
        
        d = self.run_stage("discovery", task)
        if not d.get("objects", []):
             console.log("[yellow]warning[/]: discovery yielded no objects, downstream tasks might fail.")
        p = self.run_stage("planning", task, context=d)
        e = self.run_stage("execution", task, context=p)
        
        return e.get("actions", [])

if __name__ == "__main__":
    config = {
        "discovery": "Qwen/Qwen3-VL-8B-Thinking", 
        "planning": "Qwen/Qwen3-VL-8B-Thinking",
        "execution": "Qwen/Qwen3-VL-8B-Thinking"
    }

    try:
        pipeline = RoboticPipeline(config)
        actions = pipeline.execute(
            image_path="media/scene-1.jpg", 
            task="Clear the clutter on the table and organize it in the shelves."
        )
        console.log(actions)

    except Exception as e:
        console.print_exception()
