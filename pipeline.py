"""
Robotic manipulation pipeline with discovery, planning, and execution phases.
"""

import os
import re
import json
import time

from PIL import Image
from pathlib import Path
from rich.console import Console

from typing import List, Dict, Any, Optional, Tuple

from adapters import VisionLanguageModelAdapter, LanguageModelAdapter, ModelManager

console = Console(log_time=False, log_path=False)


class SimulationAPI:
    """Mock API for RLBench simulation interactions."""

    @staticmethod
    def request_images(num_images: int = 4) -> List[Image.Image]:
        """
        Request multiple views of the scene from simulation.

        Args:
            num_images: Number of camera views to request

        Returns:
            List of PIL images
        """
        console.log(f"[dim]requesting {num_images} images from simulation[/]")
        return []

    @staticmethod
    def verify_scene(
        discovered_objects: List[Dict], discovered_surfaces: List[Dict]
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Verify discovered objects against simulation ground truth.

        Args:
            discovered_objects: List of discovered object dicts
            discovered_surfaces: List of discovered surface dicts

        Returns:
            Tuple of (success, message, metrics)
        """
        console.log("[dim]verifying against simulation ground truth[/]")
        metrics = {
            "precision": 0.95,
            "recall": 0.90,
            "f1": 0.92,
            "missing_objects": [],
            "false_positives": [],
        }
        success = metrics["f1"] > 0.85
        message = "verification passed" if success else "low accuracy detected"
        return success, message, metrics

    @staticmethod
    def execute_pddl(instructions: List[Dict]) -> Tuple[bool, str]:
        """
        Execute PDDL stream with geometric constraints.

        Args:
            instructions: List of action dicts

        Returns:
            Tuple of (success, message)
        """
        console.log("[dim]executing pddl stream[/]")
        success = True
        message = "execution successful"
        return success, message


class PipelineLogger:
    """Handles logging for the pipeline."""

    def __init__(self, base_dir: str):
        """
        Initialize pipeline logger.

        Args:
            base_dir: Directory for logs and outputs
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.base_dir / "pipeline.log"

        with open(self.log_file, "w") as f:
            f.write(f"pipeline started at {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

    def log(self, message: str):
        """
        Log a message to file.

        Args:
            message: Message to log
        """
        timestamp = time.strftime("%H:%M:%S")
        with open(self.log_file, "a") as f:
            f.write(f"[{timestamp}] {message}\n")

    def save_stage_result(self, stage: str, attempt: int, data: Dict[str, Any]):
        """
        Save stage result as JSON.

        Args:
            stage: Stage name
            attempt: Attempt number
            data: Result data to save
        """
        filename = self.base_dir / f"{stage}-attempt-{attempt}.json"
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        self.log(f"saved {stage} results to {filename}")

    def save_images(self, images: List[Image.Image], prefix: str):
        """
        Save images to disk.

        Args:
            images: List of PIL images
            prefix: Filename prefix
        """
        for i, img in enumerate(images):
            filename = self.base_dir / f"{prefix}-{i}.jpg"
            img.save(filename)
        self.log(f"saved {len(images)} images with prefix {prefix}")


class PromptManager:
    """Manages loading and templating of prompts from markdown files."""

    def __init__(self, prompt_dir: str = "prompts"):
        """
        Initialize prompt manager.

        Args:
            prompt_dir: Directory containing prompt markdown files
        """
        self.prompt_dir = Path(prompt_dir)
        self.prompts: Dict[str, str] = {}
        self._load_all_prompts()

    def _load_all_prompts(self):
        """Load all prompt files from disk."""
        if not self.prompt_dir.exists():
            console.log(
                f"[yellow]warning: prompt directory {self.prompt_dir} not found[/]"
            )
            return

        for prompt_file in self.prompt_dir.glob("*.md"):
            name = prompt_file.stem
            with open(prompt_file) as f:
                self.prompts[name] = f.read()

    def get(self, name: str, **kwargs) -> str:
        """
        Get a prompt, optionally filling in template variables.

        Args:
            name: Prompt name (without .md extension)
            **kwargs: Template variables to fill

        Returns:
            Formatted prompt string
        """
        if name not in self.prompts:
            console.log(f"[yellow]warning: prompt '{name}' not found[/]")
            return ""

        prompt = self.prompts[name]

        if kwargs:
            try:
                prompt = prompt.format(**kwargs)
            except KeyError as e:
                console.log(
                    f"[yellow]warning: missing template variable {e} in prompt '{name}'[/]"
                )

        return prompt


class RoboticPipeline:
    """Main pipeline orchestrator."""

    def __init__(
        self,
        output_dir: str = "runs",
        max_discovery_retries: int = 3,
        max_planning_retries: int = 3,
        max_replanning_attempts: int = 2,
    ):
        """
        Initialize robotic pipeline.

        Args:
            output_dir: Base directory for outputs
            max_discovery_retries: Max attempts for discovery phase
            max_planning_retries: Max attempts for planning phase
            max_replanning_attempts: Max re-planning loops
        """
        self.session_id = time.strftime("%Y%m%d%H%M%S")
        self.base_dir = os.path.join(output_dir, self.session_id)
        self.logger = PipelineLogger(self.base_dir)

        self.max_discovery_retries = max_discovery_retries
        self.max_planning_retries = max_planning_retries
        self.max_replanning_attempts = max_replanning_attempts

        self.model_manager = ModelManager()
        self._setup_models()

        self.prompts = PromptManager()

        self.sim = SimulationAPI()

        self.memory: Dict[str, Any] = {
            "discovered_objects": [],
            "discovered_surfaces": [],
            "insights": [],
            "task_history": [],
        }

        console.log(f"[bold]session[/] {self.base_dir}")

    def _setup_models(self):
        """Register all model adapters."""
        self.model_manager.register(
            "discovery", VisionLanguageModelAdapter("Qwen/Qwen3-VL-8B-Thinking")
        )

        self.model_manager.register(
            "discovery-judge",
            VisionLanguageModelAdapter("gsarch/ViGoRL-MCTS-SFT-7b-Spatial"),
        )

        self.model_manager.register("planning", LanguageModelAdapter("Qwen/Qwen3-8B"))

        self.model_manager.register(
            "planning-judge", LanguageModelAdapter("AtlaAI/Selene-1-Mini-Llama-3.1-8B")
        )

        self.model_manager.register("execution", LanguageModelAdapter("Qwen/Qwen3-8B"))

    def _extract_tags(self, tag: str, text: str) -> List[Dict]:
        """
        Extract JSON objects from XML tags.

        Args:
            tag: Tag name to extract
            text: Text to search

        Returns:
            List of parsed JSON dicts
        """
        pattern = f"<{tag}>\\s*({{.*?}})\\s*</{tag}>"
        matches = re.findall(pattern, text, re.DOTALL)
        results = []
        for m in matches:
            try:
                results.append(json.loads(m))
            except json.JSONDecodeError as e:
                console.log(f"[red]json parse error[/]: {e}")
                continue
        return results

    def _extract_verdict(self, text: str) -> Tuple[bool, str, float]:
        """
        Extract verdict and score from judge response.

        Args:
            text: Judge output text

        Returns:
            Tuple of (passed, reasoning, score)
        """
        verdict_match = re.search(
            r"<verdict>(PASS|FAIL)</verdict>", text, re.IGNORECASE
        )
        if verdict_match:
            verdict = verdict_match.group(1).upper() == "PASS"
        else:
            verdict = "PASS" in text.upper() and "FAIL" not in text.upper()

        reasoning_match = re.search(r"<reasoning>(.*?)</reasoning>", text, re.DOTALL)
        reasoning = reasoning_match.group(1).strip() if reasoning_match else text

        score_match = re.search(r"<score>([\d.]+)</score>", text, re.IGNORECASE)
        score = (
            float(score_match.group(1)) if score_match else (0.9 if verdict else 0.5)
        )

        return verdict, reasoning, score

    def discovery_phase(
        self, images: List[Image.Image], task: str
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Discovery phase: identify all objects and surfaces in the scene.
        Includes judging and verification sub-phases.

        Args:
            images: List of scene images
            task: Task description

        Returns:
            Tuple of (success, result_dict)
        """
        console.log("\n[bold underline]discovery phase[/]")
        self.logger.log("=== discovery phase ===")

        for attempt in range(1, self.max_discovery_retries + 1):
            console.log(
                f"[bold yellow]attempt {attempt}/{self.max_discovery_retries}[/]"
            )
            self.logger.log(f"discovery attempt {attempt}")

            prompt = self.prompts.get("discovery-prompt", task=task)
            system_prompt = self.prompts.get("discovery")

            discovery_model = self.model_manager.get("discovery")
            output = discovery_model.generate(
                images=images,
                prompt=prompt,
                system_prompt=system_prompt,
            )

            objects = self._extract_tags("object", output)
            surfaces = self._extract_tags("surface", output)

            console.log(
                f"[magenta]discovered[/] {len(objects)} objects, {len(surfaces)} surfaces"
            )

            result = {
                "attempt": attempt,
                "output": output,
                "objects": objects,
                "surfaces": surfaces,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            console.log("[bold cyan]judging discovery[/]")
            judge_prompt = self.prompts.get(
                "judge-discovery-prompt",
                objects=json.dumps(objects, indent=2),
                surfaces=json.dumps(surfaces, indent=2),
                task=task,
            )
            judge_system_prompt = self.prompts.get("judge-discovery")

            judge_model = self.model_manager.get("discovery-judge")
            judge_output = judge_model.generate(
                images=images,
                prompt=judge_prompt,
                system_prompt=judge_system_prompt,
            )

            verdict, reasoning, score = self._extract_verdict(judge_output)
            result["judge_verdict"] = "pass" if verdict else "fail"
            result["judge_reasoning"] = reasoning
            result["judge_score"] = score

            console.log(
                f"[bold {'green' if verdict else 'red'}]judge: {result['judge_verdict']} (score: {score:.2f})[/]"
            )

            if verdict:
                console.log("[bold cyan]verifying against simulation[/]")
                verify_success, verify_msg, metrics = self.sim.verify_scene(
                    objects, surfaces
                )

                result["verification_success"] = verify_success
                result["verification_message"] = verify_msg
                result["verification_metrics"] = metrics

                console.log(
                    f"[bold {'green' if verify_success else 'yellow'}]"
                    f"Verification: {verify_msg}[/]"
                )
                console.log(f"[dim]metrics: f1={metrics['f1']:.2f}[/]")

                self.logger.save_stage_result("discovery", attempt, result)

                if verify_success:
                    self.memory["discovered_objects"] = objects
                    self.memory["discovered_surfaces"] = surfaces
                    return True, result
            else:
                console.log("[yellow]judge rejected, retrying with feedback[/]")
                prompt = self.prompts.get(
                    "rediscovery-prompt", task=task, feedback=reasoning
                )

            self.logger.save_stage_result("discovery", attempt, result)

        console.log("[bold red]discovery failed after max retries[/]")
        return False, result

    def planning_phase(
        self, task: str, preferences: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Planning phase: generate and evaluate plan.
        Includes judging and verification sub-phases.

        Args:
            task: Task description
            preferences: Optional user preferences

        Returns:
            Tuple of (success, result_dict)
        """
        console.log("\n[bold underline]planning phase[/]")
        self.logger.log("=== planning phase ===")

        context = {
            "objects": self.memory["discovered_objects"],
            "surfaces": self.memory["discovered_surfaces"],
            "insights": self.memory.get("insights", []),
            "preferences": preferences or {},
        }

        base_prompt = self.prompts.get(
            "planning-prompt",
            task=task,
            objects=json.dumps(context["objects"], indent=2),
            surfaces=json.dumps(context["surfaces"], indent=2),
            insights=json.dumps(context["insights"], indent=2),
            preferences=json.dumps(context["preferences"], indent=2),
        )
        system_prompt = self.prompts.get("planning")

        for attempt in range(1, self.max_planning_retries + 1):
            console.log(
                f"[bold yellow]attempt {attempt}/{self.max_planning_retries}[/]"
            )
            self.logger.log(f"planning attempt {attempt}")

            planning_model = self.model_manager.get("planning")
            output = planning_model.generate(
                prompt=base_prompt, system_prompt=system_prompt
            )

            steps = self._extract_tags("step", output)

            console.log(f"[magenta]generated[/] {len(steps)} steps")

            result = {
                "attempt": attempt,
                "output": output,
                "steps": steps,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }

            if not steps:
                console.log("[yellow]no valid steps generated[/]")
                continue

            console.log("[bold cyan]judging plan[/]")
            judge_prompt = self.prompts.get(
                "judge-planning-prompt",
                task=task,
                steps=json.dumps(steps, indent=2),
                context=json.dumps(context, indent=2),
            )
            judge_system_prompt = self.prompts.get("judge-planning")

            judge_model = self.model_manager.get("planning-judge")
            judge_output = judge_model.generate(
                prompt=judge_prompt, system_prompt=judge_system_prompt
            )

            verdict, reasoning, score = self._extract_verdict(judge_output)
            violations = self._extract_tags("violation", judge_output)

            result["judge_verdict"] = "pass" if verdict else "fail"
            result["judge_reasoning"] = reasoning
            result["judge_score"] = score
            result["violations"] = violations

            console.log(
                f"[bold {'green' if verdict else 'red'}]judge: {result['judge_verdict']} (score: {score:.2f})[/]"
            )

            self.logger.save_stage_result("planning", attempt, result)

            if verdict:
                self.memory["current_plan"] = {"steps": steps, "score": score}
                return True, result
            else:
                console.log("[yellow]judge rejected, retrying[/]")
                base_prompt = self.prompts.get(
                    "replanning-prompt",
                    task=task,
                    objects=json.dumps(context["objects"], indent=2),
                    surfaces=json.dumps(context["surfaces"], indent=2),
                    insights=json.dumps(context["insights"], indent=2),
                    preferences=json.dumps(context["preferences"], indent=2),
                    feedback=reasoning,
                    violations=json.dumps(violations, indent=2),
                )

        console.log("[bold red]planning failed after max retries[/]")
        return False, result

    def memory_phase(self, task: str, plan_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Memory phase: extract insights to remember for future replans.

        Args:
            task: Task description
            plan_result: Result from planning phase

        Returns:
            Memory result dict
        """
        console.log("\n[bold underline]memory phase[/]")
        self.logger.log("=== memory phase ===")

        prompt = self.prompts.get(
            "memory-prompt",
            task=task,
            plan=json.dumps(self.memory.get("current_plan", {}), indent=2),
            objects=json.dumps(self.memory["discovered_objects"], indent=2),
            surfaces=json.dumps(self.memory["discovered_surfaces"], indent=2),
        )
        system_prompt = self.prompts.get("memory")

        planning_model = self.model_manager.get("planning")
        output = planning_model.generate(prompt=prompt, system_prompt=system_prompt)

        insights = self._extract_tags("insight", output)

        console.log(f"[magenta]generated[/] {len(insights)} insights")

        self.memory["insights"].extend(insights)

        result = {
            "output": output,
            "insights": insights,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        self.logger.save_stage_result("memory", 1, result)

        return result

    def execution_phase(self, task: str) -> Tuple[bool, Dict[str, Any]]:
        """
        Execution phase: convert plan to robotic instructions.

        Args:
            task: Task description

        Returns:
            Tuple of (success, result_dict)
        """
        console.log("\n[bold underline]execution phase[/]")
        self.logger.log("=== execution phase ===")

        plan = self.memory.get("current_plan", {})
        steps = plan.get("steps", [])

        if not steps:
            console.log("[bold red]no plan found in memory[/]")
            return False, {"error": "no plan available"}

        prompt = self.prompts.get(
            "execution-prompt", task=task, steps=json.dumps(steps, indent=2)
        )
        system_prompt = self.prompts.get("execution")

        execution_model = self.model_manager.get("execution")
        output = execution_model.generate(prompt=prompt, system_prompt=system_prompt)

        actions = self._extract_tags("action", output)

        console.log(f"[magenta]generated[/] {len(actions)} actions")

        result = {
            "output": output,
            "actions": actions,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        self.logger.save_stage_result("execution", 1, result)

        needs_rediscovery = any(a.get("name") in ["open", "close"] for a in actions)
        result["needs_rediscovery"] = needs_rediscovery

        if needs_rediscovery:
            console.log("[yellow]plan includes open/close - will need re-discovery[/]")

        self.memory["instructions"] = actions

        return True, result

    def verification_and_execution(self, images: List[Image.Image]) -> Tuple[bool, str]:
        """
        Execute PDDL stream with geometric constraints.
        If failure, triggers re-planning.

        Args:
            images: Current scene images

        Returns:
            Tuple of (success, message)
        """
        console.log("\n[bold underline]pddl execution[/]")
        self.logger.log("=== pddl execution ===")

        instructions = self.memory.get("instructions", [])

        if not instructions:
            return False, "no instructions to execute"

        success, message = self.sim.execute_pddl(instructions)

        console.log(
            f"[bold {'green' if success else 'red'}]pddl execution: {message}[/]"
        )

        self.logger.log(f"pddl execution: {success} - {message}")

        if self.memory.get("needs_rediscovery", False):
            console.log("[yellow]re-discovery triggered by open/close action[/]")
            new_images = self.sim.request_images()
            if new_images:
                discovery_success, _ = self.discovery_phase(
                    new_images, "Updated scene after container interaction"
                )
                if not discovery_success:
                    return False, "re-discovery failed"

        return success, message

    def run(
        self,
        image_paths: List[str],
        task: str,
        preferences: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run the complete pipeline.

        Args:
            image_paths: List of paths to scene images
            task: Task description
            preferences: Optional user preferences

        Returns:
            Final execution results
        """
        console.log(f"\n[bold blue]starting pipeline[/]")
        console.log(f"[bold]task[/]: {task}")
        self.logger.log(f"task: {task}")

        images = []
        for path in image_paths:
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
            except Exception as e:
                console.log(f"[red]failed to load {path}: {e}[/]")

        if not images:
            console.log("[bold red]no valid images provided[/]")
            return {"success": False, "error": "no valid images"}

        self.logger.save_images(images, "input")

        for replan_attempt in range(self.max_replanning_attempts + 1):
            if replan_attempt > 0:
                console.log(f"\n[bold yellow]re-planning attempt {replan_attempt}[/]")
                self.logger.log(f"=== re-planning attempt {replan_attempt} ===")

            discovery_success, discovery_result = self.discovery_phase(images, task)
            if not discovery_success:
                return {
                    "success": False,
                    "phase": "discovery",
                    "result": discovery_result,
                }

            planning_success, planning_result = self.planning_phase(task, preferences)
            if not planning_success:
                return {
                    "success": False,
                    "phase": "planning",
                    "result": planning_result,
                }

            memory_result = self.memory_phase(task, planning_result)

            execution_success, execution_result = self.execution_phase(task)
            if not execution_success:
                return {
                    "success": False,
                    "phase": "execution",
                    "result": execution_result,
                }

            pddl_success, pddl_message = self.verification_and_execution(images)

            if pddl_success:
                console.log("\n[bold green]pipeline completed successfully[/]")
                return {
                    "success": True,
                    "discovery": discovery_result,
                    "planning": planning_result,
                    "memory": memory_result,
                    "execution": execution_result,
                    "pddl_message": pddl_message,
                }
            else:
                console.log(f"\n[bold yellow]pddl failed: {pddl_message}[/]")
                if replan_attempt < self.max_replanning_attempts:
                    console.log("[yellow]triggering re-planning...[/]")
                    if preferences is None:
                        preferences = {}
                    preferences["previous_failure"] = pddl_message
                else:
                    console.log("[bold red]max re-planning attempts reached[/]")
                    return {
                        "success": False,
                        "phase": "pddl_execution",
                        "message": pddl_message,
                        "attempts": replan_attempt + 1,
                    }

        return {
            "success": False,
            "phase": "unknown",
            "message": "pipeline terminated unexpectedly",
        }

    def cleanup(self):
        """Clean up resources."""
        console.log("\n[bold]cleaning up[/]")
        self.model_manager.unload_all()
        console.log("[green]cleanup complete[/]")


if __name__ == "__main__":
    pipeline = RoboticPipeline(
        output_dir="runs",
        max_discovery_retries=3,
        max_planning_retries=3,
        max_replanning_attempts=2,
    )

    try:
        result = pipeline.run(
            image_paths=[
                "media/scene-1.jpg",
            ],
            task="Clear the clutter on the table and organize items in the shelves.",
            preferences={"group_similar_items": True},
        )

        console.log("\n[bold]final result[/]")
        console.log(json.dumps(result, indent=2))

    except Exception as e:
        console.print_exception()

    finally:
        pipeline.cleanup()
