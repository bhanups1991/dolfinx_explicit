# ---
# block 3: boundary conditions and time-dependent loading
# ---
import numpy as np
from dolfinx import fem
import dolfinx as dfx

from preprocessing.constants import *
from preprocessing.pulses import LoadPulse

class BoundaryConditionBuilder:
    """Constructs FEniCSx boundary conditions and maps current load values."""
    def __init__(self, domain, facet_tags, load_pulse: LoadPulse):
        self.domain = domain
        self.facet_tags = facet_tags
        self.load_pulse = load_pulse

    def build(self, V, t: float):
        """
        Generate:
        - list of Dirichlet BCs,
        - scalar traction value at time t.
        """
        bcs = []
        
        # Apply fixed endwall bc to distal end
        distal_facets = self.facet_tags.indices[self.facet_tags.values==DISTALEND]
        distal_dofs = fem.locate_dofs_topological(V, self.domain.topology.dim - 1, distal_facets)
        zero = np.array((0.0, 0.0), dtype = dfx.default_scalar_type)
        distal_bc = fem.dirichletbc(zero, distal_dofs, V)
        bcs.append(distal_bc)

        # Fetch the instantaneous pressure/traction from the pulse logic
        traction = self.load_pulse.value(t)
        return bcs, traction
