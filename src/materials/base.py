# ---
# block 5: stress update
# ---
from preprocessing.config import MaterialConfig

class BaseMaterialModel:
    def __init__(self, material: MaterialConfig):
        self.material = material
    
    def stress(self, strain, state):
        raise NotImplementedError
    
    def update_state(self, strain, state, dt):
        raise NotImplementedError
    