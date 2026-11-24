# ---
# block 2: mesh and element definition
# ---
import numpy as np
from dolfinx import mesh
from mpi4py import MPI

from preprocessing.config import GeometryConfig

class MeshBuilder:
    """Handles the creation of the finite element mesh."""
    def __init__(self, geometry: GeometryConfig, cell_type: mesh.CellType = mesh.CellType.quadrilateral, comm=MPI.COMM_WORLD):
        """Initializes with geometry parameters and optional element type selection."""
        self.geometry = geometry
        self.cell_type = cell_type
        self.comm = comm
    
    def build(self):
        """Generates a rectangular mesh based on configured geometry and cell type.
           And generates the required facet tags for boundary terms' integration.
        """
        domain = mesh.create_rectangle(
            self.comm, 
            [[0.0, 0.0], [self.geometry.length, self.geometry.height]],
            [self.geometry.nx, self.geometry.ny],
            cell_type=self.cell_type)
        
        # generate facet tags
        tdim = domain.topology.dim
        fdim = tdim - 1

        PROXIMALEND_markers    = np.sort(mesh.locate_entities_boundary(msh=domain, dim=fdim, marker=lambda x: np.isclose(x[0],0.0, atol=1e-6)))
        DISTALEND_markers   = np.sort(mesh.locate_entities_boundary(msh=domain, dim=fdim, marker=lambda x: np.isclose(x[0],self.geometry.length, atol=1e-6)))
        BOTTOMSIDE_markers  = np.sort(mesh.locate_entities_boundary(msh=domain, dim=fdim, marker=lambda x: np.isclose(x[1],0.0, atol=1e-6)))
        TOPSIDE_markers     = np.sort(mesh.locate_entities_boundary(msh=domain, dim=fdim, marker=lambda x: np.isclose(x[1],self.geometry.height, atol=1e-6)))

        all_facets = np.hstack([PROXIMALEND_markers, DISTALEND_markers, BOTTOMSIDE_markers, TOPSIDE_markers]).astype(np.int32)
        all_values = np.hstack([
            np.full_like(PROXIMALEND_markers,    1, dtype=np.int32),
            np.full_like(DISTALEND_markers,   2, dtype=np.int32),
            np.full_like(BOTTOMSIDE_markers,  3, dtype=np.int32),
            np.full_like(TOPSIDE_markers,     4, dtype=np.int32),
        ])
        facet_tags = mesh.meshtags(domain, fdim, all_facets, all_values)

        return domain, facet_tags
