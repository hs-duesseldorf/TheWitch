from ArtificialIntelligence.state_machine.state_machine import StateMachine
from shared.events import Scene

sm = StateMachine()

print("Testing scene temperatures...")

for scene in Scene:
    print(scene.value, "->", sm.get_temperature(scene))