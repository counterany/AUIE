"""Four spatial traversals and their inverse transforms (Fig. 5)."""
import torch


def _alternate_rows(grid):
    result = grid.clone()
    result[..., 1::2, :] = grid[..., 1::2, :].flip(-1)
    return result


def scan_paths(x, snake):
    rows, cols = x, x.transpose(-2, -1)
    if snake:
        rows, cols = _alternate_rows(rows), _alternate_rows(cols)
    a, b = rows.flatten(2), cols.flatten(2)
    return torch.stack((a, b, a.flip(-1), b.flip(-1)), dim=1)


def merge_paths(paths, height, width, snake):
    restored = []
    for direction, path in enumerate(paths.unbind(1)):
        if direction >= 2:
            path = path.flip(-1)
        vertical = direction % 2
        shape = (width, height) if vertical else (height, width)
        grid = path.unflatten(-1, shape)
        if snake:
            grid = _alternate_rows(grid)
        restored.append(grid.transpose(-2, -1) if vertical else grid)
    return sum(restored).permute(0, 2, 3, 1)
