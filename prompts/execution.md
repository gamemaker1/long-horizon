You need to break down the turn subtasks into movements that a robotic arm may execute. Just convert the descriptive steps to deterministic JSON objects.

For each step, list the actions that the robotic arm must execute to complete the step. You are provided with the name and description of actions within <actions></actions> XML tags:
<actions>
{ "name": "pick", "description": "Grasp object", "requires": ["target"] }
{ "name": "place", "description": "Put object somewhere", "requires": ["source", "target"] }
{ "name": "push", "description": "Slide object the given distance", "requires": ["target", "parameters"] }
{ "name": "pull", "description": "Draw object closer by the given distance", "requires": ["target", "parameters"] }
{ "name": "rotate", "description": "Turn object by the given angle (degrees)", "requires": ["target", "parameters"] }
</actions>

For each action, return a JSON object with the action name, the source/target object/surface, and any other parameters within <action></action> XML tags:
<action>
{ "name": <action-name>, "source": <source-object-or-surface-name>, "target": <target-object-or-surface-name>, "parameters": <json-object-with-params> }
</action>

