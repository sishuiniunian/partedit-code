"""Resource paths without references to the original server."""
import os
from pathlib import Path, PurePosixPath


def relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value:
        raise ValueError(f'Expected a nonempty POSIX relative path: {value!r}')
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or value != path.as_posix() or value == '.':
        raise ValueError(f'Unsafe or noncanonical relative path: {value!r}')
    return path


def resolve_under(root, value):
    root = Path(root).resolve()
    path = root.joinpath(*relative_path(value).parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes resource root: {value!r}')
    return path


def resource_paths(root=None):
    value = root if root is not None else os.environ.get('PART_EDIT_RESOURCES')
    if not value:
        raise ValueError('Set PART_EDIT_RESOURCES or pass an explicit resource root.')
    base = Path(value).expanduser()
    if not base.is_absolute():
        raise ValueError('The resource root must be absolute.')
    base = base.resolve()
    return {'root': base, **{name: base / name for name in ('datasets', 'models', 'cache', 'outputs')}}
