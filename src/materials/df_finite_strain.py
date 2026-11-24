# ---
# block 5: stress update
# ---
from materials import BaseMaterialModel

class SmallStrainDFModel(BaseMaterialModel):
    def stress(self, strain, state):
        raise NotImplementedError("Implement translated DF finite strain here.")

    def update_state(self, strain, state, dt):
        raise NotImplementedError("Implement local state update here.")
