# The Witch

A digital installation featuring a virtual fortune teller that reads visitors' palms in real time using camera detection, AI analysis, text-to-speech, and a 3D animated fortune teller.

## Architecture

```mermaid
flowchart LR
    ip[Image Processing<br/>camera, hand, seat]
    ai[AI Orchestrator<br/>state machine + websocket hub]
    models[LLM + TTS Services]
    unreal[Unreal 3D Client]
    debug[Debug UI]
    audio[Speakers / VB-Cable]

    ip -- "events + video" --> ai
    ai -- "scene transitions" --> unreal
    ai -- "debug streams" --> debug
    debug -- "manual controls" --> ai
    ai -- "prompts + speech requests" --> models
    models -- "fortune text + audio" --> ai
    ai -- "audio playback" --> audio
```

## Quick Start

## 0. Preface

If you are using a 2 PC set up, which does not use a server, you may skip ahead to step 6.
Steps 1 through 5 explain steps to set up the server environment and how to connect to it.

## 1. Install Requirements (once)

```bash
https://docs.astral.sh/uv/getting-started/installation
```

## 2. Create the Docker connection (once)

```bash
docker context create my-compute-machine --docker "host=ssh://compassionate_mestorf@10.50.60.111"
```

## 3. Enter the Server Container

```bash
docker --context my-compute-machine exec -it compute_container_compassionate_mestorf /bin/bash
```

After joining the container, always do:

```bash
cd TheWitch
```

## 4. tmux Session (IMPORTANT)

We all use the SAME shared tmux session so the server processes stay alive even after closing the terminal.

### Create the session (if it does not exist)

```bash
tmux new -s thewitch
```

### Join the shared session

```bash
tmux attach -t thewitch
```

### See existing sessions

```bash
tmux ls
```

Inside tmux, anything you start keeps running after closing the window.

Use:

```bash
Ctrl + C
```

to stop running services.

## 5. Start the Server Services

Inside `TheWitch` folder:

```bash
./witch-compose llm tts
```

This starts:

- `llm` → Ollama server
- `tts` → vLLM-Omni server

These stay running inside tmux for everyone.

## 6. Run LLM and TTS on second PC

First, make sure that both PCs have their right IP Address and the right Port selected in the .env file

Turn on the second PC and log in (password is "witch"). Afterwards, everything is controllable from the main PC.

Open PowerShell and run the following command to connect to the second PC:
```bash
ssh thewitch@10.50.10.82
```
Note that the IP Adress might change and is only the current one. Replace the IP address if necessary with the correct one of the second PC.

Afterwards, start the LLM and TTS with the following command:
```bash
./witch-compose llm tts
```
Wait until the command line is not moving anymore so that the services are fully up and running.


## 7. Run Local Services

On the main PC, run:

### Mac/Linux

```bash
./witch-compose ai ip
```

### Windows (Terminal, NOT PowerShell)

```powershell
witch-compose.cmd ai ip
```

This starts:

- `ai` → orchestration/state machine
- `ip` → camera + hand tracking

## 8. `.env` Port Setup

```dotenv
# Other ports
WITCH_AI_UI_PORT=8080
WITCH_AI_PORT=8081

# Service ports
# Put these on local pc
#WITCH_LLM_PORT=33533
#WITCH_TTS_PORT=41333
# Put these on server
WITCH_LLM_PORT=10032
WITCH_TTS_PORT=10033
```

## 9. Webcam

In `.env`:

```dotenv
WITCH_CAMERA_SOURCE=0
```

- `0` → integrated webcam
- `1` → USB webcam

## 10. Unreal Engine Connection

Audio goes to VB-Cable which Unreal can capture as input.

```text
# Same PC as AI, native Unreal:
ws://localhost:8081/ws/ai-3d

# Different PC:
ws://<AI-machine-LAN-IP>:8081/ws/ai-3d
```

`/ws/ai-3d` carries `scene_command`, `analysis_started`, `analysis_result`, and `error` events.
Unreal can acknowledge the currently pending AI event with `{"type":"event_done"}`.

## 11. Dashboard

Read-only showcase screen (`ArtificialIntelligence/assets/dashboard.html`) for the second monitor.
The mode is fixed by how it is opened and never switches on its own:

| Opened via | Mode (top right) |
|---|---|
| `ai` (`http://…:8080/dashboard`) | **LIVE**: flow, visits and speech come only from the runtime |
| the file itself or `?demo` | **SIMULATION**: complete visits are played back, nothing is started |

### Live (with `ai` running)

```text
http://localhost:8080/dashboard
```

From another PC: `http://<AI-machine-LAN-IP>:8080/dashboard`. Press `F11` for fullscreen.
The dashboard can be opened before the first guest arrives: it waits in the idle scene and stays live,
also if the runtime is briefly unreachable. If a source is missing (camera, hand tracking, LLM/TTS, GPU values),
the panel shows animated placeholders instead of staying empty.

### Offline (dashboard only)

No `ai`, `ip`, LLM or TTS and no internet needed. Open the file directly, everything is simulated.

Windows (Terminal, NOT PowerShell):

```bat
start chrome --new-window --start-fullscreen "file:///<repo>/ArtificialIntelligence/assets/dashboard.html"
```

Or double-click `ArtificialIntelligence/assets/dashboard.html`. With `ai` running, `http://localhost:8080/dashboard?demo` forces the simulation as well.

## Useful Commands

### Check GPU usage

```bash
nvidia-smi
```

Use this to see:

- which AI models are running
- GPU memory usage
- process IDs (PIDs)

This is useful if the GPU is full or old processes are still running.

### Stop a stuck process

```bash
kill <PID>
```

You get the PID from `nvidia-smi`.

### Local Audio

The AI plays TTS audio directly to VB-Cable (for Unreal) and default speakers.

For Windows/Mac: download https://vb-audio.com/Cable/ and restart device

For Linux with PipeWire/PulseAudio compatibility, create a persistent null sink:

```bash
./scripts/setup_linux_virtual_audio.sh
```

## Seat Sensor

The `ip` service publishes person-state events from the LD2410S seat sensor. For
local testing without sensor hardware:

```dotenv
WITCH_SEAT_SENSOR_OVERRIDE=true
```

All hand and person sensor state changes must remain unchanged for the configured
stability window before the AI processes them:

```env
WITCH_EVENT_STABILITY_SECONDS=2.0
```

## Custom TTS Voice

The public TTS endpoint accepts only the text input. Model selection, voice, language, fallback voice description, fixed reference text, and streaming settings are configured server-side in `.env`.

To prevent a broken model stream from blocking scene progression indefinitely,
the client terminates the upstream response after sustained near-silent output
following speech. Valid shorter pauses are buffered and played if speech resumes:

```dotenv
WITCH_TTS_MAX_DURATION_SECONDS=120
```

The anchored Base voice is stored as an offline-precomputed ICL profile:

```bash
ArtificialIntelligence/servers/tts/custom_voices/witch.safetensors
```

At startup, the TTS host:

- Starts the Qwen3-TTS Base model on a private internal port.
- Loads the precomputed `witch` profile containing its speaker embedding and reference codec tokens.
- Exposes a text-only gateway on `WITCH_TTS_PORT`.
- Uses the stored voice for every request without loading or sending reference audio.

If no complete precomputed profile or reference recording exists, the host uses the VoiceDesign model with `WITCH_TTS_VOICE_DESCRIPTION`.

To create a new anchored voice, first stop the normal `tts` service and configure `WITCH_TTS_VOICE_DESCRIPTION` and `WITCH_TTS_ANCHOR_TEXT` in `.env`. VoiceDesign follows the speaking style and pace described by `WITCH_TTS_VOICE_DESCRIPTION`.

Generate the reference recording with VoiceDesign:

```bash
./witch-compose tts-design
```

This creates and validates:

```text
ArtificialIntelligence/servers/tts/custom_voices/voice_anchor.wav
```

Then start the normal TTS service:

```bash
./witch-compose tts
```

At startup, `tts` extracts the speaker embedding and reference codec tokens from the recording, writes `custom_voice_manifest.json` and `witch.safetensors`, and starts the anchored Base voice.
