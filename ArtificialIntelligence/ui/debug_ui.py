import logging
import os
import subprocess
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

# Connection bewteen the debug_ui.html (website) and the runtime.py
# Calls happen via FastApi 
# Communicates with debug_ui.html, runtime.py and state_machine.py
# Only Changes necessary here are when aspects are added to debug_ui.html that require Information from
# the code or send Information (f.e. Button presses) to the code

# debug_ui_manual.html is currently functioning besides a few state-transition bugs
# It's usecase is to simulate certain events / state changes to make debugging easier
# it calls on simulation Methods in runtime.py, which in turn call manual scene triggers in state_machine.py

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("debug-ui")

this_dir = Path(__file__).resolve().parent.parent
html_path = this_dir / "assets" / "debug_ui.html"
html_path_manual = this_dir / "assets" / "debug_ui_manual.html"
html_path_combined = this_dir / "assets" / "debug_ui_combined.html"
html_path_dashboard = this_dir / "assets" / "dashboard.html"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_runtime = None
_state_machine = None


def set_runtime(ws_server, state_machine, runtime):
    global _runtime, _state_machine
    _runtime = runtime
    _state_machine = state_machine


def _state_response(state: str):
    return {"state": state}


@app.get("/")
@app.get("/debug_ui.html")
def get_ui():
    return FileResponse(html_path, media_type="text/html")

@app.get("/debug_ui_manual.html")
def get_manual_ui():
    return FileResponse(html_path_manual)

@app.get("/debug_ui_combined.html")
def get_combined_ui():
    return FileResponse(html_path_combined)

# Read-only showcase dashboard for the projector
@app.get("/dashboard")
def get_dashboard():
    return FileResponse(html_path_dashboard, media_type="text/html")


@app.get("/api/state")
def get_state():
    return {"state": _runtime.state}


@app.get("/api/state-machine-graph")
def get_state_machine_graph():
    try:
        graph = _state_machine.machine.get_graph().source.replace("direction LR", "direction TB")
    except Exception as e:
        logger.warning("Failed to generate state machine graph: %s", e)
        graph = "graph TD\n  error[Graph unavailable]"
    return {"graph": graph}


@app.get("/api/config")
def get_config():
    ws_port = int(os.environ["WITCH_AI_PORT"])
    return {"ws_port": ws_port}


GPU_QUERY = [
    "nvidia-smi",
    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
    "--format=csv,noheader,nounits",
]


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:  # nvidia-smi prints "[N/A]" for unsupported fields
        return None


def _read_gpu() -> dict | None:
    try:
        out = subprocess.run(
            GPU_QUERY, capture_output=True, text=True, timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        name, util, used, total, temp, power = [v.strip() for v in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return {
        "name": name,
        "utilization": _number(util),
        "memory_used_mb": _number(used),
        "memory_total_mb": _number(total),
        "temperature_c": _number(temp),
        "power_w": _number(power),
    }


# Live GPU values for the dashboard; gpu is None without nvidia-smi
@app.get("/api/system")
def get_system():
    return {"gpu": _read_gpu()}


@app.post("/api/reset")
async def reset_state():
    return _state_response(await _runtime.trigger_state_event("reset"))

@app.post("/api/trigger/{event}")
async def trigger_event(event: str):
    return _state_response(await _runtime.trigger_state_event(event))

@app.post("/api/sim_hand_event/{event}")
async def simulate_hand_event(event: str):
    return _state_response(await _runtime.simulate_hand_event(event))

@app.post("/api/sim_person_event/{event}")
async def simulate_person_event(event: str):
    return _state_response(await _runtime.simulate_person_event(event))

@app.post("/api/sim_animation_event")
async def simulate_event_done():
    return _state_response(await _runtime.acknowledge_unreal_event())

@app.post("/api/state/{state}")
def set_state(state: str):
    return _state_response(_runtime.force_state(state))

# Fetches the information to display current scene, the available triggers and the last scene
@app.get("/api/state_info")
async def get_state_info():
    current = _runtime.state_machine.state
    last = _runtime.last_scene 
    valid = _state_machine.get_available_triggers_for_scene(current)
    return {
        "current_scene": current,
        "last_scene": last,
        "valid_triggers": valid,
    }

def run():
    port = int(os.environ["WITCH_AI_UI_PORT"])
    logger.info("FastAPI server starting on 0.0.0.0:%d", port)
    uvicorn.run(app, host="0.0.0.0", port=port)
