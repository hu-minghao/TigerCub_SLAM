"""Connected surface reconstruction for MME quality visualization."""

import numpy as np
from scipy.spatial import cKDTree


def reconstruct_surface(points, values, valid, spacing=0.3, target_faces=5000):
    """Reconstruct a connected triangle surface and interpolate per-vertex MME."""
    try:
        import vtk
        from vtk.util import numpy_support
    except ImportError as error:
        raise RuntimeError("VTK is required for --view surface: pip install vtk") from error
    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if not valid.any():
        raise ValueError("No valid MME points for surface reconstruction")
    if spacing <= 0:
        raise ValueError("Surface spacing must be positive")
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_support.numpy_to_vtk(
        np.ascontiguousarray(points, dtype=np.float32), deep=True))
    polydata = vtk.vtkPolyData()
    polydata.SetPoints(vtk_points)
    reconstruct = vtk.vtkSurfaceReconstructionFilter()
    reconstruct.SetInputData(polydata)
    reconstruct.SetSampleSpacing(float(spacing))
    reconstruct.Update()
    contour = vtk.vtkMarchingCubes()
    contour.SetInputConnection(reconstruct.GetOutputPort())
    contour.SetValue(0, 0.0)
    contour.Update()
    if contour.GetOutput().GetNumberOfCells() == 0:
        raise ValueError("Surface reconstruction produced an empty mesh; try larger --surface-spacing")
    input_cells = contour.GetOutput().GetNumberOfCells()
    reduction = max(0.0, 1.0 - float(target_faces) / max(input_cells, 1))
    if reduction > 0.0:
        decimate = vtk.vtkQuadricDecimation()
        decimate.SetInputConnection(contour.GetOutputPort())
        decimate.SetTargetReduction(reduction)
        decimate.Update()
        source = decimate.GetOutput()
    else:
        source = contour.GetOutput()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(source)
    triangles.Update()
    output = triangles.GetOutput()
    vertices = numpy_support.vtk_to_numpy(output.GetPoints().GetData()).astype(np.float64)
    cell_array = output.GetPolys()
    id_list = vtk.vtkIdList()
    faces = []
    for index in range(cell_array.GetNumberOfCells()):
        cell_array.GetCell(index, id_list)
        ids = [id_list.GetId(k) for k in range(id_list.GetNumberOfIds())]
        if len(ids) == 3:
            faces.append(ids)
    faces = np.asarray(faces, dtype=np.int64)
    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Surface reconstruction produced no triangles")
    valid_points = points[valid]
    valid_values = values[valid]
    tree = cKDTree(valid_points)
    neighbors = min(6, len(valid_points))
    distances, indices = tree.query(vertices, k=neighbors)
    if neighbors == 1:
        vertex_mme = valid_values[indices]
    else:
        weights = 1.0 / (distances + 1e-6)
        vertex_mme = np.sum(weights * valid_values[indices], axis=1) / np.sum(weights, axis=1)
    return {
        "vertices": vertices,
        "faces": faces,
        "vertex_mme": vertex_mme,
        "input_cells": int(input_cells),
        "spacing": float(spacing),
    }
